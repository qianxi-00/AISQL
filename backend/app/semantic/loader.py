"""Semantic catalog loader and compact M-Schema builder (SQLBot-inspired)."""

from __future__ import annotations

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

        # Precompute adjacency list for 1-hop relation expansion
        self.adjacency: dict[str, set[str]] = {name: set() for name in self.table_map}
        for rel in self.relations:
            src_tbl = str(rel.get("from", "")).split(".")[0]
            dst_tbl = str(rel.get("to", "")).split(".")[0]
            if src_tbl in self.table_map and dst_tbl in self.table_map and src_tbl != dst_tbl:
                self.adjacency[src_tbl].add(dst_tbl)
                self.adjacency[dst_tbl].add(src_tbl)

    def get_examples(self, dialect: str = "mysql") -> list[dict[str, Any]]:
        return self.sql_examples.get(dialect.lower(), self.sql_examples.get("mysql", []))

    def build_m_schema(
        self,
        table_names: list[str],
        matched_terms: list[dict[str, Any]] | None = None,
        matched_dicts: list[str] | None = None,
        dialect: str = "mysql",
        max_chars: int = 8000,
    ) -> str:
        """Build a compact M-Schema block with examples, foreign keys, dicts, and rules."""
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

            # Include verified JSON schema keys if this table has one
            for json_col_key, schema_info in self.json_schemas.items():
                if json_col_key.startswith(f"{name}."):
                    key_summary = ", ".join(
                        f"{k}({v.get('meaning', '')})"
                        for k, v in list((schema_info.get("keys") or {}).items())[:18]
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
            lines.extend(fk_lines[:20])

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
            text = text[: max_chars - 24] + "\n... (M-Schema truncated)"
        return text
