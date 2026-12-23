"""Semantic catalog loader and compact M-Schema builder (SQLBot-inspired)."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Any

import yaml


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


class SemanticCatalog:
    """In-memory semantic layer loaded from semantic/ YAML files."""

    def __init__(self, semantic_dir: Path, datasource: str = "gz_correction") -> None:
        self.semantic_dir = semantic_dir
        self.datasource = datasource

        ds_data = _load_yaml(semantic_dir / "datasources" / f"{datasource}.yaml")
        self.metadata: dict[str, Any] = ds_data.get("metadata", {})
        self.business_rules: list[dict[str, Any]] = ds_data.get("business_rules", [])
        self.json_schemas: dict[str, Any] = ds_data.get("json_schemas", {})
        self.relations: list[dict[str, Any]] = ds_data.get("relations", [])
        self.tables: list[dict[str, Any]] = ds_data.get("tables", [])
        self.table_map: dict[str, dict[str, Any]] = {t["name"]: t for t in self.tables if "name" in t}
        self.whitelist_tables: list[str] = list(self.table_map.keys())
        self.pii_columns: set[str] = set(
            (self.metadata.get("pii_columns_policy") or {}).get("mask_or_block_by_default", [])
        )

        # Dictionaries (prefer standalone file, fallback to embedded datasource dictionaries)
        dict_data = _load_yaml(semantic_dir / "dictionaries.yaml")
        if not dict_data:
            dict_data = ds_data.get("dictionaries", {})
        self.dictionaries: dict[str, Any] = dict_data

        # Terms
        terms_data = _load_yaml(semantic_dir / "terms.yaml")
        self.terms: list[dict[str, Any]] = terms_data.get("terms", [])

        # Themes, KPIs, and 48 indicators
        themes_data = _load_yaml(semantic_dir / "themes.yaml")
        self.overview_meta: dict[str, Any] = themes_data.get("overview_meta", {})
        self.overview_kpis: list[dict[str, Any]] = themes_data.get("overview_kpis", [])
        self.themes: list[dict[str, Any]] = themes_data.get("themes", [])
        self.indicator_groups: list[dict[str, Any]] = themes_data.get("indicator_groups", [])
        self.indicator_map: dict[str, dict[str, Any]] = {}
        for grp in self.indicator_groups:
            for item in grp.get("items", []):
                self.indicator_map[item["code"]] = {**item, "group": grp["group"]}

        # Dialect SQL few-shot examples
        self.sql_examples: dict[str, list[dict[str, Any]]] = {}
        examples_dir = semantic_dir / "sql_examples"
        if examples_dir.exists():
            for fp in sorted(examples_dir.glob("*.yaml")):
                ex_data = _load_yaml(fp)
                dialect_key = ex_data.get("dialect") or fp.stem
                self.sql_examples[dialect_key] = ex_data.get("examples", [])

        # Precompute adjacency list & edge map for BFS shortest-path join discovery
        self.adjacency: dict[str, set[str]] = {name: set() for name in self.table_map}
        self._relation_edges: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for rel in self.relations:
            src_tbl = str(rel.get("from", "")).split(".")[0]
            dst_tbl = str(rel.get("to", "")).split(".")[0]
            if src_tbl in self.table_map and dst_tbl in self.table_map and src_tbl != dst_tbl:
                self.adjacency[src_tbl].add(dst_tbl)
                self.adjacency[dst_tbl].add(src_tbl)
                self._relation_edges.setdefault((src_tbl, dst_tbl), []).append(rel)
                self._relation_edges.setdefault((dst_tbl, src_tbl), []).append(rel)

    def get_examples(self, dialect: str = "mysql") -> list[dict[str, Any]]:
        return self.sql_examples.get(dialect.lower(), self.sql_examples.get("mysql", []))

    def build_table_directory(self) -> str:
        """Build a compact 40-table global directory (< 1,500 tokens) for fast-LLM schema linking."""
        lines: list[str] = [
            f"【{self.datasource} 40 张白名单核心表全览目录（表名严格区分大小写）】"
        ]
        for tbl in self.tables:
            name = tbl["name"]
            biz = tbl.get("business_name", "")
            domain = tbl.get("domain", "")
            est = tbl.get("estimated_rows", "?")
            cols = [c["name"] for c in tbl.get("core_columns", [])[:8]]
            soft = tbl.get("soft_delete")
            hint = ""
            if isinstance(soft, dict) and soft.get("column"):
                hint = f"软删:{soft['column']}={soft.get('active_value', 0)}"
            if name == "t_sj_localinfo":
                hint = (hint + "; " if hint else "") + "89万行大表须带time条件,汇总优先t_sj_localinfo_check"
            elif name == "t_sj_prisonerinfo":
                hint = (hint + "; " if hint else "") + "在矫is_del=0&correction_status='11';解矫is_del=1"
            elif name == "t_sj_outbound_personal":
                hint = "type=0为对象,勿按personal_id连主档"
            lines.append(
                f"- {name} | {biz} | {domain} | 关键列:{','.join(cols)} | ~{est}行"
                + (f" | {hint}" if hint else "")
            )
        return "\n".join(lines)

    def find_join_paths(self, selected_tables: list[str]) -> tuple[list[str], list[str]]:
        """Run BFS over the 42-relation graph to add missing bridge tables and warn on 1:N fanout."""
        valid = [t for t in dict.fromkeys(selected_tables) if t in self.table_map]
        if len(valid) <= 1:
            return valid, []

        expanded: list[str] = list(valid)
        expanded_set: set[str] = set(expanded)
        join_hints: list[str] = []
        seen_edges: set[tuple[str, str]] = set()

        # Connect every selected table to the first anchor table via shortest BFS path (preferring core bridge tables)
        anchor = "t_sj_prisonerinfo" if "t_sj_prisonerinfo" in expanded_set else expanded[0]
        for target in list(valid):
            if target == anchor:
                continue
            path = self._bfs_path(anchor, target)
            if not path or len(path) > 4:
                continue
            for node in path:
                if node not in expanded_set:
                    expanded.append(node)
                    expanded_set.add(node)
            for u, v in zip(path, path[1:]):
                edge_key = (min(u, v), max(u, v))
                if edge_key in seen_edges:
                    continue
                seen_edges.add(edge_key)
                rels = self._relation_edges.get((u, v)) or []
                if rels:
                    rel = rels[0]
                    rel_type = rel.get("type", "N:1")
                    extra = f" AND {rel['extra_on']}" if rel.get("extra_on") else ""
                    note = f"（{rel['note']}）" if rel.get("note") else ""
                    join_hints.append(f"{rel['from']} = {rel['to']}{extra} [{rel_type}]{note}")

        # Detect multi-child 1:N fanout risk: >=2 N:1 child tables joining to the same parent
        children_by_parent: dict[str, list[str]] = {}
        for rel in self.relations:
            src_tbl = str(rel.get("from", "")).split(".")[0]
            dst_tbl = str(rel.get("to", "")).split(".")[0]
            rel_type = str(rel.get("type", ""))
            if src_tbl in expanded_set and dst_tbl in expanded_set and rel_type.startswith("N:1"):
                if src_tbl != "t_sj_terminal_dict" and dst_tbl != "t_sj_terminal_dict":
                    children_by_parent.setdefault(dst_tbl, []).append(src_tbl)

        for parent, children in children_by_parent.items():
            uniq_children = list(dict.fromkeys(children))
            if len(uniq_children) >= 2:
                join_hints.append(
                    f"【防1:N多表重复聚合警告】{', '.join(uniq_children)} 均为 {parent} 的多行子表（N:1），"
                    "同时聚合多个子表或同时统计主表人数与子表次数时，必须先在独立 CTE 中各自按外键预聚合后再 LEFT JOIN 主表，严禁直接多表连 JOIN 导致笛卡尔积重复计数！"
                )

        return expanded, join_hints

    def _bfs_path(self, start: str, goal: str) -> list[str] | None:
        if start == goal:
            return [start]
        queue: deque[list[str]] = deque([[start]])
        visited: set[str] = {start}
        while queue:
            path = queue.popleft()
            curr = path[-1]
            # Sort neighbors so t_sj_prisonerinfo is preferred as a clean hub bridge
            neighbors = sorted(
                self.adjacency.get(curr, ()),
                key=lambda n: (0 if n == "t_sj_prisonerinfo" else 1, n),
            )
            for nb in neighbors:
                if nb in visited:
                    continue
                # Avoid hopping through N:N institution table as an intermediate bridge
                rels = self._relation_edges.get((curr, nb)) or []
                if nb != goal and rels and "N:N" in str(rels[0].get("type", "")):
                    continue
                new_path = path + [nb]
                if nb == goal:
                    return new_path
                visited.add(nb)
                if len(new_path) <= 4:
                    queue.append(new_path)
        return None

    def build_m_schema(
        self,
        table_names: list[str],
        matched_terms: list[dict[str, Any]] | None = None,
        matched_dicts: list[str] | None = None,
        dialect: str = "mysql",
        max_chars: int = 12000,
        join_path_hints: list[str] | None = None,
        probed_values: list[dict[str, Any]] | None = None,
    ) -> str:
        """Build a compact M-Schema block with examples, foreign keys, join paths, probed live values, dicts, and rules."""
        selected = [t for t in table_names if t in self.table_map]
        selected_set = set(selected)
        case_flag = self.metadata.get("case_sensitive_table_names", True)

        lines: list[str] = [
            f"【DB_ID】 {self.datasource} (dialect={dialect}, case_sensitive_table_names={case_flag})",
            "【Schema】",
        ]

        for name in selected:
            tbl = self.table_map[name]
            biz = tbl.get("business_name", "")
            est = tbl.get("estimated_rows", "?")
            soft = tbl.get("soft_delete")
            soft_str = ""
            if isinstance(soft, dict) and soft.get("column"):
                soft_str = f" | soft_delete: {soft['column']}={soft.get('active_value', 0)}"
                if soft.get("caution"):
                    soft_str += f" ({soft['caution']})"

            lines.append(f"# Table: {name} ({biz}, ~{est} rows{soft_str})")
            if tbl.get("description"):
                lines.append(f"  -- {tbl['description']}")
            lines.append("[")
            for col in tbl.get("core_columns", []):
                col_desc = f"  ({col['name']}:{col.get('type', 'varchar')}, {col.get('comment', '')}"
                examples = col.get("examples")
                if examples:
                    ex_text = ", ".join(str(x) for x in examples[:6])
                    col_desc += f", Examples: [{ex_text}]"
                col_desc += "),"
                lines.append(col_desc)
            lines.append("]")

            # Include ALL verified JSON schema keys (all 28 keys for t_sj_prisonerinfo_detail.json)
            for json_col_key, schema_info in self.json_schemas.items():
                if json_col_key.startswith(f"{name}."):
                    key_summary = ", ".join(
                        f"{k}({v.get('meaning', '')}:{v.get('json_type', '')})"
                        for k, v in (schema_info.get("keys") or {}).items()
                    )
                    lines.append(f"  -- JSON keys for {json_col_key}: {key_summary}")

        # Foreign keys / relations among selected tables
        fk_lines: list[str] = []
        for rel in self.relations:
            src_tbl = str(rel.get("from", "")).split(".")[0]
            dst_tbl = str(rel.get("to", "")).split(".")[0]
            if src_tbl in selected_set and dst_tbl in selected_set:
                extra = f" AND {rel['extra_on']}" if rel.get("extra_on") else ""
                note = f"  -- {rel['note']}" if rel.get("note") else ""
                fk_lines.append(f"{rel['from']} = {rel['to']}{extra}{note}")
        if fk_lines:
            lines.append("【Foreign keys】")
            lines.extend(fk_lines[:24])

        # Explicit BFS join paths and 1:N anti-fanout hints
        if join_path_hints:
            lines.append("【Join Path & Anti-Fanout Hints】")
            for h in join_path_hints[:12]:
                lines.append(f"- {h}")

        # Live probed DB values (Value Linking)
        if probed_values:
            lines.append("【Probed Live DB Values (已实库探查验证的真实库值)】")
            for pv in probed_values[:12]:
                matched_str = " | ".join(str(x) for x in (pv.get("matched") or [])[:6])
                lines.append(f"- [{pv.get('category', 'val')}] {pv.get('query', '')} => {matched_str}")

        # Matched dictionaries
        core_dicts = self.dictionaries.get("core_types", {})
        dict_keys = list(dict.fromkeys(matched_dicts or []))
        if dict_keys:
            lines.append("【Dictionaries】")
            for dk in dict_keys[:6]:
                info = core_dicts.get(dk)
                if not info:
                    continue
                items_str = ", ".join(f"{k}={v}" for k, v in list((info.get("items") or {}).items())[:10])
                lines.append(f"- {dk} ({info.get('name', '')}): {items_str}")

        # Matched business term rules + key global rules
        rule_lines: list[str] = []
        for t in (matched_terms or [])[:5]:
            if t.get("rule"):
                rule_lines.append(f"- [{t['term']}] {t['rule']}")
        for rule in self.business_rules[:8]:
            rule_text = " ".join(str(rule.get("rule", "")).split())
            rule_lines.append(f"- [{rule.get('title', rule.get('id', ''))}] {rule_text}")

        if rule_lines:
            lines.append("【Business Rules】")
            lines.extend(rule_lines)

        text = "\n".join(lines)
        if len(text) > max_chars:
            suffix = "\n... (M-Schema truncated)"
            text = text[: max(0, max_chars - len(suffix))] + suffix
        return text
