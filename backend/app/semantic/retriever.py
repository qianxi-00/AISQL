"""Hybrid 4-in-1 semantic table/term/example retriever (keyword + TF-IDF/embedding + exact pin + 1-hop)."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import httpx

from app.config import Settings
from app.semantic.loader import SemanticCatalog

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    """Lightweight Chinese bigram/unigram + ASCII identifier tokenizer (no heavy ML deps)."""
    tokens: list[str] = []
    for seg in _TOKEN_RE.findall(text.lower()):
        if seg.isascii():
            tokens.append(seg)
            if "_" in seg:
                tokens.extend(p for p in seg.split("_") if len(p) >= 2)
        else:
            if len(seg) == 1:
                tokens.append(seg)
            else:
                # Chinese character bigrams + full phrase for short terms
                for i in range(len(seg) - 1):
                    tokens.append(seg[i : i + 2])
                if len(seg) <= 6:
                    tokens.append(seg)
    return tokens


@dataclass
class RetrievalResult:
    tables: list[str] = field(default_factory=list)
    table_scores: dict[str, float] = field(default_factory=dict)
    matched_terms: list[dict[str, Any]] = field(default_factory=list)
    matched_dicts: list[str] = field(default_factory=list)
    examples: list[dict[str, Any]] = field(default_factory=list)
    m_schema: str = ""
    retrieval_mode: str = "hybrid_lexical_tfidf"


class SemanticRetriever:
    """Four-in-one hybrid retriever: 0.6*keyword + 0.4*vec_or_tfidf + exact pin + 1-hop."""

    def __init__(self, catalog: SemanticCatalog, settings: Settings | None = None) -> None:
        self.catalog = catalog
        self.settings = settings

        self._table_docs: dict[str, str] = {}
        self._table_tf: dict[str, Counter[str]] = {}
        self._idf: dict[str, float] = {}
        self._table_vecs: dict[str, dict[str, float]] = {}
        self._embedding_cache: dict[str, list[float]] = {}
        self._build_tfidf_index()

    def _build_tfidf_index(self) -> None:
        df: Counter[str] = Counter()
        for tbl in self.catalog.tables:
            name = tbl["name"]
            col_text = " ".join(
                f"{c['name']} {c.get('comment', '')} {' '.join(map(str, c.get('examples') or []))}"
                for c in tbl.get("core_columns", [])
            )
            doc = " ".join(
                [
                    name,
                    tbl.get("domain", ""),
                    tbl.get("business_name", ""),
                    tbl.get("description", ""),
                    col_text,
                ]
            )
            self._table_docs[name] = doc
            tf = Counter(tokenize(doc))
            self._table_tf[name] = tf
            for tok in tf:
                df[tok] += 1

        n_docs = max(len(self.catalog.tables), 1)
        self._idf = {tok: math.log((n_docs + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}

        for name, tf in self._table_tf.items():
            vec = {tok: (1.0 + math.log(cnt)) * self._idf.get(tok, 1.0) for tok, cnt in tf.items()}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            self._table_vecs[name] = {k: v / norm for k, v in vec.items()}

    def _tfidf_scores(self, query: str) -> dict[str, float]:
        q_tf = Counter(tokenize(query))
        if not q_tf:
            return {name: 0.0 for name in self.catalog.table_map}
        q_vec = {tok: (1.0 + math.log(cnt)) * self._idf.get(tok, 1.0) for tok, cnt in q_tf.items()}
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0
        q_vec = {k: v / q_norm for k, v in q_vec.items()}

        scores: dict[str, float] = {}
        for name, t_vec in self._table_vecs.items():
            dot = sum(val * t_vec.get(tok, 0.0) for tok, val in q_vec.items())
            scores[name] = max(0.0, min(1.0, dot))
        return scores

    def _try_embedding_scores(self, query: str) -> dict[str, float] | None:
        """Optional OpenAI-compatible embedding similarity with graceful fallback."""
        if not self.settings or not self.settings.embedding_configured:
            return None
        try:
            url = self.settings.embedding_base_url.rstrip("/") + "/embeddings"
            headers = {"Authorization": f"Bearer {self.settings.embedding_api_key}"}

            # Embed uncached table docs once
            missing_names = [n for n in self.catalog.table_map if n not in self._embedding_cache]
            if missing_names:
                inputs = [self._table_docs[n][:512] for n in missing_names]
                resp = httpx.post(
                    url,
                    json={"model": self.settings.embedding_model, "input": inputs},
                    headers=headers,
                    timeout=10.0,
                )
                resp.raise_for_status()
                data = resp.json().get("data", [])
                for name, item in zip(missing_names, data):
                    self._embedding_cache[name] = item["embedding"]

            q_resp = httpx.post(
                url,
                json={"model": self.settings.embedding_model, "input": [query[:512]]},
                headers=headers,
                timeout=8.0,
            )
            q_resp.raise_for_status()
            q_emb = q_resp.json()["data"][0]["embedding"]
            q_norm = math.sqrt(sum(x * x for x in q_emb)) or 1.0

            scores: dict[str, float] = {}
            for name, emb in self._embedding_cache.items():
                norm = math.sqrt(sum(x * x for x in emb)) or 1.0
                cos = sum(a * b for a, b in zip(q_emb, emb)) / (q_norm * norm)
                scores[name] = max(0.0, min(1.0, (cos + 1.0) / 2.0))
            return scores
        except Exception:
            return None

    def retrieve(
        self,
        question: str,
        dialect: str = "mysql",
        top_k: int = 10,
        max_schema_chars: int = 8000,
    ) -> RetrievalResult:
        q_lower = question.lower()
        q_tokens = set(tokenize(question))

        # 1. Term recall & exact dictionary mapping
        matched_terms: list[dict[str, Any]] = []
        matched_dicts: list[str] = []
        pinned_tables: set[str] = set()
        term_boost: Counter[str] = Counter()

        for term_entry in self.catalog.terms:
            candidates = [term_entry.get("term", "")] + list(term_entry.get("synonyms") or [])
            hits = [c for c in candidates if c and c.lower() in q_lower]
            if hits:
                matched_terms.append(term_entry)
                for dk in term_entry.get("dicts") or []:
                    if dk not in matched_dicts:
                        matched_dicts.append(dk)
                for idx, tbl_name in enumerate(term_entry.get("tables") or []):
                    if tbl_name in self.catalog.table_map:
                        term_boost[tbl_name] += 1.0 if idx == 0 else 0.7
                        if idx == 0:
                            pinned_tables.add(tbl_name)

        # 2. Explicit table name detection (word-boundary exact match, always preserved!)
        explicit_tables: set[str] = set()
        for tbl_name in self.catalog.whitelist_tables:
            if re.search(rf"(?<![a-z0-9_]){re.escape(tbl_name.lower())}(?![a-z0-9_])", q_lower):
                explicit_tables.add(tbl_name)

        # 3. Keyword score per table
        keyword_scores: dict[str, float] = {}
        for name, tbl in self.catalog.table_map.items():
            score = 0.0
            if name in explicit_tables:
                score += 2.0
            biz = tbl.get("business_name", "").lower()
            domain = tbl.get("domain", "").lower()
            if biz and any(part in q_lower for part in re.split(r"[、/（）()\s-]+", biz) if len(part) >= 2):
                score += 0.9
            if domain and domain in q_lower:
                score += 0.5

            # Column comment & name token overlap
            doc_tokens = set(self._table_tf[name].keys())
            overlap = len(q_tokens & doc_tokens)
            if q_tokens:
                score += min(1.0, overlap / max(len(q_tokens), 3))

            score += min(1.5, term_boost.get(name, 0.0))
            keyword_scores[name] = min(1.0, score / 1.8)

        # 4. Vector / TF-IDF semantic score
        emb_scores = self._try_embedding_scores(question)
        retrieval_mode = "hybrid_embedding" if emb_scores is not None else "hybrid_lexical_tfidf"
        sem_scores = emb_scores if emb_scores is not None else self._tfidf_scores(question)

        # 5. Hybrid score: 0.6 * keyword + 0.4 * vec_or_tfidf + exact pin boost
        combined: dict[str, float] = {}
        for name in self.catalog.whitelist_tables:
            s = 0.6 * keyword_scores.get(name, 0.0) + 0.4 * sem_scores.get(name, 0.0)
            if name in explicit_tables:
                s += 1.5
            elif name in pinned_tables:
                s += 0.55
            combined[name] = round(s, 4)

        ranked = sorted(combined.items(), key=lambda kv: kv[1], reverse=True)

        # Filter to meaningful candidates first
        selected: list[str] = []
        for name, score in ranked:
            if name in explicit_tables or name in pinned_tables or score >= 0.14:
                selected.append(name)
            if len(selected) >= min(top_k, 7):
                break

        # Fallback to core table if nothing matched
        if not selected and "t_sj_prisonerinfo" in self.catalog.table_map:
            selected = ["t_sj_prisonerinfo", "t_sfdn_prisonerinfo"]

        # 6. 1-hop relation auto-expansion (fill up to top_k, prioritizing core bridge tables)
        if len(selected) < top_k:
            neighbor_candidates: Counter[str] = Counter()
            for base_tbl in selected[:4]:
                for nb in self.catalog.adjacency.get(base_tbl, ()):
                    if nb not in selected:
                        weight = 0.25 + combined.get(nb, 0.0)
                        if nb in ("t_sj_prisonerinfo", "t_sfdn_prisonerinfo", "t_sj_terminal_dict"):
                            weight += 0.2
                        neighbor_candidates[nb] = max(neighbor_candidates[nb], weight)

            for nb, score in neighbor_candidates.most_common():
                if len(selected) >= top_k:
                    break
                if score >= 0.30:
                    selected.append(nb)

        # Always keep explicit tables at front (deterministically ordered by score)
        if explicit_tables:
            ordered_explicit = sorted(explicit_tables, key=lambda t: combined.get(t, 0.0), reverse=True)
            selected = list(dict.fromkeys(ordered_explicit + selected))[:top_k]

        # 7. Select top dialect SQL examples overlapping selected tables / pattern tags / question tokens
        examples = self.rank_examples(question, selected, dialect=dialect, limit=5)

        # 8. Build compact M-Schema
        m_schema = self.catalog.build_m_schema(
            table_names=selected,
            matched_terms=matched_terms,
            matched_dicts=matched_dicts,
            dialect=dialect,
            max_chars=max_schema_chars,
        )

        return RetrievalResult(
            tables=selected,
            table_scores={t: combined.get(t, 0.0) for t in selected},
            matched_terms=matched_terms,
            matched_dicts=matched_dicts,
            examples=examples,
            m_schema=m_schema,
            retrieval_mode=retrieval_mode,
        )

    @staticmethod
    def infer_pattern_tags(question: str, selected_tables: set[str]) -> set[str]:
        """Infer SQL structural pattern tags from question phrasing and selected tables."""
        tags: set[str] = set()
        if any(k in question for k in ("每区前", "每个区", "各区前", "排名前", "每组前", "Top", "top", "前2", "前3", "前5")):
            tags.add("window_topn")
        if any(k in question for k in ("环比", "同比", "增长率", "变化率", "逐月变化")):
            tags.add("mom_growth")
        if any(k in question for k in ("从未", "没有过", "未曾", "没请过", "未缺卡", "无越界", "差集", "不在")):
            tags.add("negation_not_exists")
        if "t_sj_prisonerinfo_detail" in selected_tables or any(
            k in question for k in ("月度考核", "达标", "学习时长", "服务时长", "集中教育时长", "思想汇报次数")
        ):
            tags.add("json_kpi")
        if len(selected_tables) >= 3:
            tags.add("multi_join")
            tags.add("anti_fanout_cte")
            tags.add("cross_domain")
        if "t_sj_terminal_dict" in selected_tables or any(
            k in question for k in ("罪名", "学历", "文化程度", "管理级别", "矫正类别", "缓刑", "管制")
        ):
            tags.add("dict_decode")
        if any(k in question for k in ("按月", "每月", "逐月", "趋势", "变化")):
            tags.add("time_trend")
        if any(k in question for k in ("解矫", "期满", "终止", "移出", "结束类型", "历史上")):
            tags.add("historical_release")
        if "t_sj_leave_record" in selected_tables or any(k in question for k in ("请假时长", "请假超过", "外出请假")):
            tags.add("leave_duration")
        if any(k in question for k in ("打卡", "编号", "个人")):
            tags.add("person_detail")
        return tags

    def rank_examples(
        self,
        question: str,
        selected_tables: list[str] | set[str],
        dialect: str = "mysql",
        limit: int = 5,
    ) -> list[dict[str, Any]]:
        """Rank golden Few-Shot examples: 0.45*table_overlap + 0.30*pattern_tags + 0.25*lexical_sim."""
        tbl_set = set(selected_tables)
        q_toks = set(tokenize(question))
        q_tags = self.infer_pattern_tags(question, tbl_set)

        scored: list[tuple[float, dict[str, Any]]] = []
        for ex in self.catalog.get_examples(dialect):
            ex_tables = set(ex.get("tables") or [])
            tbl_score = len(ex_tables & tbl_set) / max(len(ex_tables | tbl_set), 1) if (ex_tables or tbl_set) else 0.0
            # Boost when all example tables are subset of selected tables
            if ex_tables and ex_tables.issubset(tbl_set):
                tbl_score = min(1.0, tbl_score + 0.35)

            ex_tags = set(ex.get("tags") or [])
            tag_score = len(ex_tags & q_tags) / max(len(q_tags), 1) if (ex_tags and q_tags) else 0.0

            ex_text = f"{ex.get('question', '')} {ex.get('sql_pattern', '')}"
            ex_toks = set(tokenize(ex_text))
            lex_score = len(q_toks & ex_toks) / max(len(q_toks), 1) if q_toks else 0.0

            score = 0.45 * tbl_score + 0.30 * tag_score + 0.25 * lex_score
            if score > 0.05:
                scored.append((score, ex))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [ex for _, ex in scored[:limit]]

    def _rank_examples(
        self,
        question: str,
        selected_tables: set[str],
        dialect: str,
        limit: int = 3,
    ) -> list[dict[str, Any]]:
        return self.rank_examples(question, selected_tables, dialect=dialect, limit=limit)
