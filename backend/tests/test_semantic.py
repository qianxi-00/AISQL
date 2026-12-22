"""Unit tests for semantic catalog loading, M-Schema assembly, and hybrid table retrieval."""

from __future__ import annotations

from pathlib import Path

import pytest

from app.semantic.loader import SemanticCatalog
from app.semantic.retriever import SemanticRetriever

SEMANTIC_DIR = Path(__file__).resolve().parents[2] / "semantic"


@pytest.fixture(scope="module")
def catalog() -> SemanticCatalog:
    return SemanticCatalog(SEMANTIC_DIR, datasource="gz_correction")


@pytest.fixture(scope="module")
def retriever(catalog: SemanticCatalog) -> SemanticRetriever:
    return SemanticRetriever(catalog=catalog, settings=None)


def test_loads_40_whitelist_tables_and_metadata(catalog: SemanticCatalog) -> None:
    assert len(catalog.tables) == 40
    assert len(catalog.whitelist_tables) == 40
    assert len(catalog.relations) == 42
    assert len(catalog.business_rules) == 8
    assert "JZLB" in catalog.dictionaries.get("core_types", {})
    assert len(catalog.terms) >= 10
    assert len(catalog.themes) == 9
    assert len(catalog.overview_kpis) == 5

    # Verify all 48 prototype indicators across 7 groups
    assert len(catalog.indicator_groups) == 7
    total_indicators = sum(len(g["items"]) for g in catalog.indicator_groups)
    assert total_indicators == 48

    # Verify dialect examples exist for both mysql and dm
    assert len(catalog.get_examples("mysql")) >= 5
    assert len(catalog.get_examples("dm")) >= 2

    # Ensure excluded noise tables are NOT in whitelist
    for noise in ("t_sj_servesentenceuser", "t_sj_prisonerinfo_bak_20261113", "QRTZ_TRIGGERS"):
        assert noise not in catalog.table_map


def test_m_schema_assembly_and_budget(catalog: SemanticCatalog) -> None:
    m_schema = catalog.build_m_schema(
        table_names=["t_sj_prisonerinfo", "t_sfdn_prisonerinfo", "t_sj_terminal_dict"],
        matched_terms=catalog.terms[:2],
        matched_dicts=["JZLB", "GLLB"],
        dialect="mysql",
        max_chars=6000,
    )
    assert "【DB_ID】 gz_correction" in m_schema
    assert "# Table: t_sj_prisonerinfo" in m_schema
    assert "Examples:" in m_schema
    assert "【Foreign keys】" in m_schema
    assert "【Dictionaries】" in m_schema
    assert "【Business Rules】" in m_schema
    assert len(m_schema) <= 6000


def test_hybrid_retriever_recalls_expected_tables_without_noise(retriever: SemanticRetriever) -> None:
    # 1. Crime distribution -> t_sj_prisonerinfo + t_sj_terminal_dict
    r_charge = retriever.retrieve("统计在矫人员高频罪名排名前10")
    assert "t_sj_prisonerinfo" in r_charge.tables
    assert "t_sj_terminal_dict" in r_charge.tables
    assert len(r_charge.tables) <= 10

    # 2. Leave records -> t_sj_leave_record
    r_leave = retriever.retrieve("本月请假外出和销假记录统计")
    assert "t_sj_leave_record" in r_leave.tables

    # 3. Location anomaly -> prefers t_sj_localinfo_check
    r_loc = retriever.retrieve("本月缺卡、超时和越界人天数统计")
    assert "t_sj_localinfo_check" in r_loc.tables

    # 4. Explicit table mention is always preserved at top
    r_explicit = retriever.retrieve("查询 t_sj_prisonerinfo_detail 近6个月达标率")
    assert r_explicit.tables[0] == "t_sj_prisonerinfo_detail"

    # 5. No excluded tables ever appear
    for res in (r_charge, r_leave, r_loc, r_explicit):
        assert "t_sj_servesentenceuser" not in res.tables
        assert all("_bak_" not in t for t in res.tables)
