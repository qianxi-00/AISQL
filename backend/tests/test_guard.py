"""Unit tests for AST-based SQL guard, whitelist enforcement, large-table guard, and dialect transpiler."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.db.guard import SqlGuard, apply_org_scope, transpile_dialect
from app.schemas import OrgContext
from app.semantic.loader import SemanticCatalog

SEMANTIC_DIR = Path(__file__).resolve().parents[2] / "semantic"


@pytest.fixture(scope="module")
def guard() -> SqlGuard:
    catalog = SemanticCatalog(SEMANTIC_DIR, datasource="gz_correction")
    return SqlGuard(whitelist_tables=catalog.whitelist_tables, max_limit=1000, dialect="mysql")


def test_allows_valid_select_and_with_cte(guard: SqlGuard) -> None:
    sql = """
    WITH active AS (
      SELECT id, charge FROM t_sj_prisonerinfo WHERE is_del = 0 AND correction_status = '11'
    )
    SELECT COALESCE(d.name, a.charge) AS charge_name, COUNT(*) AS cnt
    FROM active a
    LEFT JOIN t_sj_terminal_dict d ON d.type = 'ZM' AND d.code = a.charge
    GROUP BY charge_name
    ORDER BY cnt DESC
    LIMIT 10
    """
    res = guard.validate_and_rewrite(sql)
    assert res.ok, res.error
    assert set(res.tables_referenced) == {"t_sj_prisonerinfo", "t_sj_terminal_dict"}
    assert "LIMIT 10" in res.sql.upper()


@pytest.mark.parametrize(
    "bad_sql",
    [
        "DELETE FROM t_sj_prisonerinfo WHERE id = 1",
        "UPDATE t_sj_prisonerinfo SET is_del = 1 WHERE id = 1",
        "INSERT INTO t_sj_focus (prisoner_id) VALUES (1)",
        "DROP TABLE t_sj_prisonerinfo",
        "TRUNCATE TABLE t_sj_prisonerinfo",
        "ALTER TABLE t_sj_prisonerinfo ADD COLUMN x INT",
        "SELECT * FROM t_sj_prisonerinfo; DROP TABLE t_sj_prisonerinfo",
        "SELECT * FROM t_sj_prisonerinfo INTO OUTFILE '/tmp/x.csv'",
        "SELECT * FROM information_schema.tables",
        "SELECT SLEEP(5) FROM t_sj_prisonerinfo",
        "SHOW TABLES",
    ],
)
def test_blocks_non_readonly_and_dangerous_sql(guard: SqlGuard, bad_sql: str) -> None:
    res = guard.validate_and_rewrite(bad_sql)
    assert not res.ok, f"Expected guard to block: {bad_sql}"


@pytest.mark.parametrize(
    "bad_table",
    [
        "t_sj_prisonerinfo_bak_20261113",
        "t_sj_servesentenceuser",
        "t_sj_log_202612",
        "QRTZ_TRIGGERS",
    ],
)
def test_blocks_non_whitelisted_tables(guard: SqlGuard, bad_table: str) -> None:
    res = guard.validate_and_rewrite(f"SELECT COUNT(*) FROM {bad_table}")
    assert not res.ok
    assert "白名单" in (res.error or "")


def test_enforces_exact_case_table_names(guard: SqlGuard) -> None:
    res = guard.validate_and_rewrite("SELECT COUNT(*) FROM T_SJ_PRISONERINFO WHERE is_del = 0")
    assert not res.ok
    assert "大小写" in (res.error or "")
    assert "t_sj_prisonerinfo" in (res.error or "")


def test_handles_reserved_backtick_delete_column(guard: SqlGuard) -> None:
    sql = """
    SELECT leave_type, COUNT(*) AS cnt
    FROM t_sj_leave_record
    WHERE `delete` = 0 AND status = 0
    GROUP BY leave_type
    """
    res = guard.validate_and_rewrite(sql)
    assert res.ok, res.error
    assert "`delete`" in res.sql
    assert "LIMIT 1000" in res.sql.upper()


def test_outer_limit_injection_and_clamping_does_not_touch_cte(guard: SqlGuard) -> None:
    # Missing outer limit -> injected on outermost SELECT only
    sql_no_limit = """
    WITH base AS (
      SELECT id FROM t_sj_prisonerinfo WHERE is_del = 0
    )
    SELECT COUNT(*) AS cnt FROM base
    """
    res1 = guard.validate_and_rewrite(sql_no_limit)
    assert res1.ok, res1.error
    assert res1.sql.upper().endswith("LIMIT 1000")
    assert res1.sql.upper().count("LIMIT") == 1

    # Excess outer limit -> clamped to 1000
    res2 = guard.validate_and_rewrite("SELECT id FROM t_sj_prisonerinfo LIMIT 5000")
    assert res2.ok, res2.error
    assert "LIMIT 1000" in res2.sql.upper()
    assert "5000" not in res2.sql


def test_large_table_localinfo_guard(guard: SqlGuard) -> None:
    # No time filter -> blocked
    res_bad = guard.validate_and_rewrite("SELECT COUNT(*) FROM t_sj_localinfo WHERE del = 0")
    assert not res_bad.ok
    assert "t_sj_localinfo_check" in (res_bad.error or "")

    # With time filter -> allowed
    res_ok = guard.validate_and_rewrite(
        "SELECT COUNT(*) FROM t_sj_localinfo WHERE del = 0 AND time >= '2026-11-01 00:00:00'"
    )
    assert res_ok.ok, res_ok.error


def test_dialect_transpile_and_org_scope_hook() -> None:
    mysql_sql = "SELECT `delete`, COUNT(*) AS cnt FROM t_sj_leave_record WHERE `delete` = 0 GROUP BY `delete` LIMIT 10"
    dm_sql = transpile_dialect(mysql_sql, source="mysql", target="dm")
    assert '"delete"' in dm_sql
    pg_sql = transpile_dialect(mysql_sql, source="mysql", target="postgresql")
    assert '"delete"' in pg_sql

    scoped = apply_org_scope(mysql_sql, OrgContext(org_level="city"))
    assert scoped == mysql_sql
