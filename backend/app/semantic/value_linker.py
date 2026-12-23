"""Runtime Value Linking: fast bounded read-only DB probing for persons, orgs, dicts, and enums."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any

from app.db.engine import DatabaseClient, mask_code, mask_name
from app.db.guard import SqlGuard
from app.schemas import DisambiguationOption
from app.semantic.loader import SemanticCatalog

# Colloquial phrase -> canonical dictionary search terms
_COLLOQUIAL_DICT_EXPAND: dict[str, list[str]] = {
    "酒驾": ["危险驾驶"],
    "醉驾": ["危险驾驶"],
    "喝酒开车": ["危险驾驶"],
    "偷东西": ["盗窃"],
    "偷窃": ["盗窃"],
    "小偷": ["盗窃"],
    "骗钱": ["诈骗", "骗取"],
    "金融诈骗": ["骗取贷款", "非法吸收公众存款", "金融"],
    "吸毒": ["毒品", "走私、贩卖、运输、制造毒品"],
    "涉毒": ["毒品"],
    "打架": ["故意伤害", "寻衅滋事"],
    "闹事": ["寻衅滋事"],
    "赌博": ["赌博", "开设赌场"],
    "枪支": ["枪支"],
}

# Tables with high-value low-cardinality enum columns worth caching
_ENUM_PROBE_SPEC: dict[str, list[tuple[str, str]]] = {
    "t_sj_leave_record": [("leave_type", "`delete` = 0 AND status = 0")],
    "t_sj_status_change_apply": [("apply_type", "del = 0"), ("approval_status", "del = 0")],
    "t_sj_terminal_superviseplace_change": [("change_scope", "del = 0")],
    "correction_person_tag_relation": [("tag_group_name", "deleted = 0"), ("tag_name", "deleted = 0")],
}


@dataclass
class ProbedValueItem:
    category: str  # person | org | dict | enum
    query: str
    matched: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "category": self.category,
            "query": self.query,
            "matched": self.matched,
        }


@dataclass
class ValueLinkResult:
    probed_values: list[ProbedValueItem] = field(default_factory=list)
    person_status: str = "none"  # none | resolved | ambiguous | not_found
    person_target: str | None = None
    resolved_person: dict[str, Any] | None = None
    disambiguation_options: list[DisambiguationOption] = field(default_factory=list)
    duration_ms: int = 0

    def to_trace_list(self) -> list[dict[str, Any]]:
        return [item.to_dict() for item in self.probed_values]


class ValueLinker:
    """Fast, guarded runtime DB prober that eliminates value-guessing 0-row SQL errors."""

    CACHE_TTL_SEC = 300.0

    def __init__(
        self,
        catalog: SemanticCatalog,
        db: DatabaseClient,
        guard: SqlGuard,
    ) -> None:
        self.catalog = catalog
        self.db = db
        self.guard = guard
        self._enum_cache: dict[str, tuple[float, list[str]]] = {}

    def _run_guarded(self, sql: str, params: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        g = self.guard.validate_and_rewrite(sql)
        if not g.ok:
            return []
        try:
            res = self.db.execute_readonly(g.sql, params=params, timeout_sec=5)
            return res.rows
        except Exception:
            return []

    def _fmt_name(self, name: str | None) -> str:
        if self.db.settings.mask_pii:
            return mask_name(name)
        return str(name).strip() if name else "未知"

    def _fmt_code(self, code: str | None) -> str:
        if self.db.settings.mask_pii:
            return mask_code(code)
        return str(code).strip() if code else ""

    def probe(
        self,
        *,
        person_names: list[str] | None = None,
        person_codes: list[str] | None = None,
        org_names: list[str] | None = None,
        dict_keywords: list[str] | None = None,
        selected_tables: list[str] | None = None,
        original_question: str = "",
    ) -> ValueLinkResult:
        t0 = time.perf_counter()
        result = ValueLinkResult()

        if not self.db.settings.db_configured:
            result.duration_ms = int((time.perf_counter() - t0) * 1000)
            return result

        # 1. Person probing (exact code > exact name > fuzzy name)
        codes = [c.strip() for c in (person_codes or []) if c and c.strip()]
        names = [n.strip() for n in (person_names or []) if n and n.strip()]
        if codes or names:
            self._probe_person(codes, names, original_question, result)

        # 2. Org / district / judicial office probing
        for org_q in list(dict.fromkeys(o.strip() for o in (org_names or []) if o and o.strip()))[:4]:
            self._probe_org(org_q, result)

        # 3. Dictionary code probing (crimes, education, leave types, etc.)
        expanded_kws: list[str] = []
        for kw in (dict_keywords or []):
            k = kw.strip()
            if not k:
                continue
            if k in _COLLOQUIAL_DICT_EXPAND:
                expanded_kws.extend(_COLLOQUIAL_DICT_EXPAND[k])
            else:
                expanded_kws.append(k)
        # Also detect colloquial hints directly in question
        for slang, targets in _COLLOQUIAL_DICT_EXPAND.items():
            if slang in original_question:
                expanded_kws.extend(targets)

        for kw in list(dict.fromkeys(expanded_kws))[:5]:
            self._probe_dict(kw, result)

        # 4. Cached low-cardinality enum values for selected tables
        for tbl in (selected_tables or [])[:6]:
            if tbl in _ENUM_PROBE_SPEC:
                for col, where_clause in _ENUM_PROBE_SPEC[tbl]:
                    vals = self._probe_enum_cached(tbl, col, where_clause)
                    if vals:
                        result.probed_values.append(
                            ProbedValueItem(
                                category="enum",
                                query=f"{tbl}.{col}",
                                matched=vals[:10],
                            )
                        )

        result.duration_ms = int((time.perf_counter() - t0) * 1000)
        return result

    def _probe_person(
        self,
        codes: list[str],
        names: list[str],
        original_question: str,
        result: ValueLinkResult,
    ) -> None:
        if codes:
            code = codes[0]
            result.person_target = code
            rows = self._run_guarded(
                """
                SELECT p.id, p.SQJZRYBH, p.real_name, p.is_del, p.correction_status,
                       COALESCE(s.org_area, '未归属区') AS district_name,
                       COALESCE(s.org_name, '未归属司法所') AS office_name
                FROM t_sj_prisonerinfo p
                LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
                WHERE p.SQJZRYBH = :code
                LIMIT 10
                """,
                params={"code": code},
            )
        else:
            name = names[0]
            result.person_target = name
            rows = self._run_guarded(
                """
                SELECT p.id, p.SQJZRYBH, p.real_name, p.is_del, p.correction_status,
                       COALESCE(s.org_area, '未归属区') AS district_name,
                       COALESCE(s.org_name, '未归属司法所') AS office_name
                FROM t_sj_prisonerinfo p
                LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
                WHERE p.real_name = :exact_name OR p.real_name LIKE :like_name
                LIMIT 10
                """,
                params={"exact_name": name, "like_name": f"%{name}%"},
            )
            exact = [r for r in rows if str(r.get("real_name") or "").strip() == name]
            if exact:
                rows = exact

        if not rows:
            result.person_status = "not_found"
            result.probed_values.append(
                ProbedValueItem(category="person", query=result.person_target or "", matched=["未匹配到记录"])
            )
            return

        if len(rows) > 1 and not codes:
            # If exactly 1 active (is_del == 0) record exists and question isn't asking for historical/all/homonyms,
            # auto-resolve to the sole active person rather than blocking with released archive noise!
            wants_history_or_all = any(
                kw in original_question
                for kw in ("历史", "全部", "所有", "已解矫", "解矫", "期满", "曾经", "重名")
            )
            active_rows = [r for r in rows if int(r.get("is_del") or 0) == 0]
            if len(active_rows) == 1 and not wants_history_or_all:
                person = active_rows[0]
                released_cnt = len(rows) - 1
                result.person_status = "resolved"
                result.resolved_person = person
                disp_nm = self._fmt_name(person.get("real_name"))
                disp_code = self._fmt_code(person.get("SQJZRYBH"))
                result.probed_values.append(
                    ProbedValueItem(
                        category="person",
                        query=result.person_target or "",
                        matched=[
                            f"id={person.get('id')}, real_name='{disp_nm}', SQJZRYBH='{disp_code}', "
                            f"区县='{person.get('district_name')}', 司法所='{person.get('office_name')}', "
                            f"状态=在矫(is_del=0)（已优先匹配唯一在矫档案，另有 {released_cnt} 条历史已解矫同名记录）"
                        ],
                    )
                )
                return

            result.person_status = "ambiguous"
            clean_q = re.sub(r"^\s*查询编号\s*[A-Za-z0-9_-]+\s*[:：]?\s*", "", original_question.strip())
            opts: list[DisambiguationOption] = []
            matched_labels: list[str] = []
            for r in rows[:10]:
                disp_nm = self._fmt_name(r.get("real_name"))
                disp_code = self._fmt_code(r.get("SQJZRYBH"))
                dist = r.get("district_name") or "未归属区"
                st_tag = "在矫" if int(r.get("is_del") or 0) == 0 else "已解矫"
                label = f"{disp_nm}（{disp_code} · {dist} · {st_tag}）"
                matched_labels.append(label)
                opts.append(
                    DisambiguationOption(
                        label=label,
                        prompt=f"查询编号 {r.get('SQJZRYBH')}：{clean_q or '日常定位情况和打卡明细'}",
                    )
                )
            result.disambiguation_options = opts
            result.probed_values.append(
                ProbedValueItem(category="person", query=result.person_target or "", matched=matched_labels)
            )
            return

        person = rows[0]
        result.person_status = "resolved"
        result.resolved_person = person
        disp_nm = self._fmt_name(person.get("real_name"))
        disp_code = self._fmt_code(person.get("SQJZRYBH"))
        state_str = "在矫(is_del=0)" if int(person.get("is_del") or 0) == 0 else "已解矫/移出/终止(is_del=1)"
        result.probed_values.append(
            ProbedValueItem(
                category="person",
                query=result.person_target or "",
                matched=[
                    f"id={person.get('id')}, real_name='{disp_nm}', SQJZRYBH='{disp_code}', "
                    f"区县='{person.get('district_name')}', 司法所='{person.get('office_name')}', 状态={state_str}"
                ],
            )
        )

    def _probe_org(self, org_q: str, result: ValueLinkResult) -> None:
        like_pat = f"%{org_q}%"
        rows = self._run_guarded(
            """
            SELECT DISTINCT org_area, org_name
            FROM t_sfdn_prisonerinfo
            WHERE del = 0 AND (org_area LIKE :pat OR org_name LIKE :pat)
            LIMIT 8
            """,
            params={"pat": like_pat},
        )
        if not rows:
            return
        matched: list[str] = []
        seen: set[str] = set()
        for r in rows:
            area = str(r.get("org_area") or "").strip()
            office = str(r.get("org_name") or "").strip()
            if area and org_q in area and f"org_area='{area}'" not in seen:
                seen.add(f"org_area='{area}'")
                matched.append(f"org_area='{area}'")
            if office and org_q in office and f"org_name='{office}'" not in seen:
                seen.add(f"org_name='{office}'")
                matched.append(f"org_name='{office}' (所属区={area or '未知'})")
        if not matched:
            for r in rows[:4]:
                area = str(r.get("org_area") or "").strip()
                office = str(r.get("org_name") or "").strip()
                matched.append(f"org_area='{area}', org_name='{office}'")
        result.probed_values.append(ProbedValueItem(category="org", query=org_q, matched=matched[:6]))

    def _probe_dict(self, kw: str, result: ValueLinkResult) -> None:
        rows = self._run_guarded(
            """
            SELECT type, code, name
            FROM t_sj_terminal_dict
            WHERE name LIKE :pat
            ORDER BY CASE WHEN name = :exact THEN 0 ELSE 1 END, CHAR_LENGTH(name) ASC
            LIMIT 6
            """,
            params={"pat": f"%{kw}%", "exact": kw},
        )
        if not rows:
            return
        matched = [f"type='{r['type']}', code='{r['code']}', name='{r['name']}'" for r in rows]
        result.probed_values.append(ProbedValueItem(category="dict", query=kw, matched=matched))

    def _probe_enum_cached(self, table: str, col: str, where_clause: str) -> list[str]:
        cache_key = f"{table}.{col}"
        now = time.monotonic()
        cached = self._enum_cache.get(cache_key)
        if cached and (now - cached[0]) < self.CACHE_TTL_SEC:
            return cached[1]
        rows = self._run_guarded(
            f"SELECT DISTINCT {col} AS val FROM {table} WHERE {where_clause} AND {col} IS NOT NULL LIMIT 12"
        )
        vals = [str(r["val"]) for r in rows if r.get("val") is not None and str(r["val"]).strip() != ""]
        self._enum_cache[cache_key] = (now, vals)
        return vals
