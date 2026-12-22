"""AST-based read-only SQL guard, table whitelist enforcer, and dialect transpiler."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterable

import sqlglot
from sqlglot import exp

from app.schemas import OrgContext

# Forbidden AST statement / clause types (any write, DDL, transaction, or side-effect)
_FORBIDDEN_EXPRESSIONS = tuple(
    expr_cls
    for expr_cls in (
        getattr(exp, name, None)
        for name in (
            "Insert",
            "Update",
            "Delete",
            "Drop",
            "Alter",
            "Create",
            "TruncateTable",
            "Merge",
            "Command",
            "Transaction",
            "Commit",
            "Rollback",
            "Set",
            "Use",
            "Grant",
            "Revoke",
            "Show",
            "Describe",
            "Into",
            "LockingStatement",
            "LoadData",
            "Copy",
            "Pragma",
            "Attach",
            "Detach",
        )
    )
    if expr_cls is not None
)

_FORBIDDEN_SCHEMAS = {
    "information_schema",
    "mysql",
    "performance_schema",
    "sys",
    "pg_catalog",
}

_FORBIDDEN_FUNCTIONS = {
    "sleep",
    "benchmark",
    "load_file",
    "sys_exec",
    "sys_eval",
    "get_lock",
    "release_lock",
    "is_free_lock",
    "is_used_lock",
    "xp_cmdshell",
    "pg_sleep",
    "dbms_lock",
}

_SQLGLOT_DIALECT_MAP = {
    "mysql": "mysql",
    "dm": "oracle",
    "kingbase": "postgres",
    "postgresql": "postgres",
    "postgres": "postgres",
}

_LARGE_TABLE_TIME_GUARD = {
    "t_sj_localinfo": {
        "time_column": "time",
        "alternative": "t_sj_localinfo_check",
    }
}


@dataclass
class GuardResult:
    ok: bool
    sql: str
    checks: list[str] = field(default_factory=list)
    error: str | None = None
    hints: list[str] = field(default_factory=list)
    tables_referenced: list[str] = field(default_factory=list)


def strip_sql_fences(raw_sql: str) -> str:
    """Remove optional markdown code fences and trailing semicolons."""
    text = raw_sql.strip()
    fence_match = re.match(r"^```(?:sql)?\s*(.*?)\s*```$", text, flags=re.IGNORECASE | re.DOTALL)
    if fence_match:
        text = fence_match.group(1).strip()
    return text.rstrip(";").strip()


def transpile_dialect(sql: str, source: str = "mysql", target: str = "dm") -> str:
    """Transpile SQL across dialects (MySQL <-> DM/Oracle/Kingbase/PostgreSQL)."""
    src = _SQLGLOT_DIALECT_MAP.get(source.lower(), source.lower())
    tgt = _SQLGLOT_DIALECT_MAP.get(target.lower(), target.lower())
    cleaned = strip_sql_fences(sql)
    if not cleaned:
        return cleaned
    if src == tgt:
        return cleaned
    transpiled = sqlglot.transpile(cleaned, read=src, write=tgt, identify=False)
    return transpiled[0] if transpiled else cleaned


def apply_org_scope(sql: str, org_context: OrgContext | None = None) -> str:
    """Row-level organization scope hook (ready for district/office RBAC enforcement).

    Currently returns SQL unchanged for city-level or unset org_context;
    district/office scope filtering is applied by theme executors and can be
    extended here for AST-level predicate injection when production RBAC is enabled.
    """
    if org_context is None or org_context.org_level == "city" or not (org_context.org_code or org_context.org_name):
        return sql
    # ponytail: 当前测试期由主题工具显式按 org_name 过滤；接入正式 RBAC 后在此对 AST 注入机构租户条件
    return sql


class SqlGuard:
    """Strict read-only SQL AST guard."""

    def __init__(
        self,
        whitelist_tables: Iterable[str],
        max_limit: int = 1000,
        dialect: str = "mysql",
        allowed_schemas: Iterable[str] | None = None,
    ) -> None:
        self.whitelist_exact: set[str] = set(whitelist_tables)
        self.whitelist_lower: dict[str, str] = {t.lower(): t for t in self.whitelist_exact}
        self.max_limit = max_limit
        self.dialect = dialect
        self.allowed_schemas = {s.lower() for s in (allowed_schemas or {"gz_correction"})}

    def validate_and_rewrite(
        self,
        raw_sql: str,
        dialect: str | None = None,
        org_context: OrgContext | None = None,
    ) -> GuardResult:
        checks: list[str] = []
        hints: list[str] = []
        active_dialect = dialect or self.dialect
        sg_dialect = _SQLGLOT_DIALECT_MAP.get(active_dialect.lower(), "mysql")

        cleaned = strip_sql_fences(raw_sql)
        if not cleaned:
            return GuardResult(ok=False, sql="", error="SQL 为空，拒绝执行。")

        # Quick check for forbidden file export keywords before AST parse
        if re.search(r"\bINTO\s+(OUTFILE|DUMPFILE)\b", cleaned, flags=re.IGNORECASE):
            return GuardResult(ok=False, sql=cleaned, error="禁止使用 INTO OUTFILE / DUMPFILE 导出文件。")

        try:
            statements = [s for s in sqlglot.parse(cleaned, read=sg_dialect) if s is not None]
        except Exception as exc:
            return GuardResult(ok=False, sql=cleaned, error=f"SQL 语法解析失败：{exc}")

        if len(statements) != 1:
            return GuardResult(
                ok=False,
                sql=cleaned,
                error=f"仅允许执行单条只读 SELECT 查询（当前解析出 {len(statements)} 条语句）。",
            )

        ast = statements[0]
        checks.append("single_statement")

        # 1. Root must be SELECT or set operation (UNION/INTERSECT/EXCEPT)
        if not isinstance(ast, (exp.Select, exp.Union)):
            return GuardResult(
                ok=False,
                sql=cleaned,
                error=f"仅允许只读 SELECT / WITH...SELECT 查询，已拦截 {type(ast).__name__} 语句。",
            )

        # 2. Traverse AST for any forbidden DML/DDL/side-effect expressions
        for node in ast.walk():
            if isinstance(node, _FORBIDDEN_EXPRESSIONS):
                return GuardResult(
                    ok=False,
                    sql=cleaned,
                    error=f"检测到禁止的非只读或高危语法节点：{type(node).__name__}。",
                )
            if isinstance(node, (exp.Func, exp.Anonymous)):
                func_name = (
                    node.name.lower()
                    if isinstance(node, exp.Anonymous)
                    else (node.sql_name() or "").lower()
                )
                if func_name in _FORBIDDEN_FUNCTIONS:
                    return GuardResult(
                        ok=False,
                        sql=cleaned,
                        error=f"检测到禁止的高危函数：{func_name}()。",
                    )
        checks.append("readonly_ast")

        # 3. Collect CTE aliases (so CTE names are not treated as physical tables)
        cte_aliases: set[str] = set()
        for cte in ast.find_all(exp.CTE):
            alias_name = cte.alias_or_name
            if alias_name:
                cte_aliases.add(alias_name.lower())

        # 4. Validate physical table references against exact-case whitelist
        referenced_tables: list[str] = []
        seen_tables: set[str] = set()
        for table in ast.find_all(exp.Table):
            table_name = table.name
            if not table_name:
                continue
            if table_name.lower() in cte_aliases and not table.db:
                continue

            schema_name = (table.db or "").strip()
            if schema_name:
                if schema_name.lower() in _FORBIDDEN_SCHEMAS:
                    return GuardResult(
                        ok=False,
                        sql=cleaned,
                        error=f"禁止访问系统元数据模式：{schema_name}。",
                    )
                if self.allowed_schemas and schema_name.lower() not in self.allowed_schemas:
                    return GuardResult(
                        ok=False,
                        sql=cleaned,
                        error=f"表所属库 `{schema_name}` 不在允许范围内。",
                    )

            if table_name not in self.whitelist_exact:
                lower_key = table_name.lower()
                if lower_key in self.whitelist_lower:
                    exact = self.whitelist_lower[lower_key]
                    return GuardResult(
                        ok=False,
                        sql=cleaned,
                        error=(
                            f"表名大小写不匹配（lower_case_table_names=0）："
                            f"收到 `{table_name}`，白名单精确表名为 `{exact}`。"
                        ),
                        hints=[f"请将 `{table_name}` 改为 `{exact}`"],
                    )
                return GuardResult(
                    ok=False,
                    sql=cleaned,
                    error=f"表 `{table_name}` 不在 40 张业务白名单范围内，已拦截。",
                )

            if table_name not in seen_tables:
                seen_tables.add(table_name)
                referenced_tables.append(table_name)

        checks.append(f"whitelist_exact({len(referenced_tables)} tables)")

        # 5. Large-table time filter guard (t_sj_localinfo)
        for guard_table, cfg in _LARGE_TABLE_TIME_GUARD.items():
            if guard_table in seen_tables:
                if not self._has_time_predicate_for_table(ast, guard_table, cfg["time_column"]):
                    alt = cfg["alternative"]
                    return GuardResult(
                        ok=False,
                        sql=cleaned,
                        error=(
                            f"性能护栏拦截：`{guard_table}` 为 89.4 万行定位大表，"
                            f"禁止无 `{cfg['time_column']}` 时间过滤条件的全表扫描。"
                            f"请优先改查汇总表 `{alt}`，或在 WHERE 中补充 `{cfg['time_column']}` 时间区间条件。"
                        ),
                        hints=[f"优先使用 {alt}", f"或增加 WHERE {cfg['time_column']} >= ... 条件"],
                        tables_referenced=referenced_tables,
                    )
        checks.append("large_table_time_guard")

        # 6. Enforce outer-most LIMIT <= max_limit without touching CTEs or subqueries
        ast = self._enforce_outer_limit(ast, self.max_limit)
        checks.append(f"outer_limit<={self.max_limit}")

        rewritten = ast.sql(dialect=sg_dialect)
        rewritten = apply_org_scope(rewritten, org_context)

        return GuardResult(
            ok=True,
            sql=rewritten,
            checks=checks,
            hints=hints,
            tables_referenced=referenced_tables,
        )

    @staticmethod
    def _enforce_outer_limit(ast: exp.Expression, max_limit: int) -> exp.Expression:
        """Clamp or attach LIMIT strictly on the outermost SELECT/UNION node."""
        limit_node = ast.args.get("limit")
        if limit_node is None:
            return ast.limit(max_limit)

        limit_expr = limit_node.expression
        if isinstance(limit_expr, exp.Literal) and limit_expr.is_int:
            val = int(limit_expr.this)
            if val > max_limit or val <= 0:
                limit_node.set("expression", exp.Literal.number(max_limit))
        else:
            limit_node.set("expression", exp.Literal.number(max_limit))
        return ast

    @staticmethod
    def _has_time_predicate_for_table(
        ast: exp.Expression, table_name: str, time_col: str
    ) -> bool:
        """Verify every SELECT referencing `table_name` has a WHERE referencing `time_col`."""
        target_selects: list[exp.Select] = []
        for select in ast.find_all(exp.Select):
            # Only inspect tables directly in this SELECT's FROM / JOIN (not nested subqueries)
            direct_tables: list[exp.Table] = []
            from_clause = select.args.get("from_")
            if from_clause is not None:
                direct_tables.extend(_direct_tables_in_clause(from_clause))
            for join in select.args.get("joins") or []:
                direct_tables.extend(_direct_tables_in_clause(join))

            matched_aliases: set[str] = set()
            for tbl in direct_tables:
                if tbl.name == table_name:
                    matched_aliases.add(tbl.name.lower())
                    if tbl.alias:
                        matched_aliases.add(tbl.alias.lower())

            if not matched_aliases:
                continue

            target_selects.append(select)
            where_clause = select.args.get("where")
            if where_clause is None:
                return False

            found_time_col = False
            for col in where_clause.find_all(exp.Column):
                if col.name.lower() == time_col.lower():
                    col_table = (col.table or "").lower()
                    if not col_table or col_table in matched_aliases:
                        found_time_col = True
                        break
            if not found_time_col:
                return False

        return bool(target_selects)


def _direct_tables_in_clause(clause: exp.Expression) -> list[exp.Table]:
    """Return physical Table nodes directly referenced by FROM/JOIN without descending into subqueries."""
    tables: list[exp.Table] = []
    stack = [clause]
    while stack:
        node = stack.pop()
        if isinstance(node, exp.Table):
            tables.append(node)
            continue
        if isinstance(node, (exp.Subquery, exp.Select, exp.Union)):
            continue
        for child in node.iter_expressions():
            stack.append(child)
    return tables
