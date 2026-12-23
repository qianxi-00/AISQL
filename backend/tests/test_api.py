"""API and SSE contract tests covering health, overview, indicators, sessions CRUD, context inheritance, disambiguation, and DEBUG_TRACE=false gating."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.config import Settings
from app.db.engine import QueryExecutionResult
from app.main import create_app

SEMANTIC_DIR = Path(__file__).resolve().parents[2] / "semantic"


def _make_settings(
    tmp_path: Path,
    debug_trace: bool = True,
    db_configured: bool = False,
    mask_pii: bool = False,
) -> Settings:
    return Settings(
        _env_file=None,
        APP_ENV="test",
        DEBUG_TRACE=debug_trace,
        MASK_PII=mask_pii,
        DB_DIALECT="mysql",
        DB_HOST="127.0.0.1" if db_configured else "",
        DB_PORT=3306,
        DB_USER="ro_test" if db_configured else "",
        DB_PASSWORD="secret_test_value" if db_configured else "",
        DB_NAME="gz_correction" if db_configured else "",
        LLM_BASE_URL="https://api.deepseek.com/v1",
        LLM_API_KEY="",
        LLM_MODEL="deepseek-chat",
        SESSION_DB_PATH=str(tmp_path / "sessions.db"),
        SEMANTIC_DIR=str(SEMANTIC_DIR),
        DATASOURCE_NAME="gz_correction",
    )


def _parse_sse(raw_text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in raw_text.splitlines():
        line = line.strip()
        if line.startswith("data:"):
            payload = line[len("data:") :].strip()
            if payload:
                events.append(json.loads(payload))
    return events


def test_health_overview_and_indicator_endpoints(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, debug_trace=True))
    with TestClient(app) as client:
        # 1. /health
        r = client.get("/api/v1/health")
        assert r.status_code == 200
        h = r.json()
        assert h["status"] == "ok"
        assert h["db_connected"] is False
        assert h["llm_configured"] is False
        assert h["debug_trace_allowed"] is True
        assert h["datasource"] == "gz_correction"

        # 2. /overview
        r_ov = client.get("/api/v1/overview")
        assert r_ov.status_code == 200
        ov = r_ov.json()
        assert len(ov["kpis"]) == 5
        assert len(ov["themes"]) == 9
        assert len(ov["indicator_groups"]) == 7
        assert sum(len(g["items"]) for g in ov["indicator_groups"]) == 48

        # 3. /themes/indicator (pending_source indicator)
        r_ind = client.get("/api/v1/themes/indicator", params={"code": "ind_03"})
        assert r_ind.status_code == 200
        ind = r_ind.json()
        assert ind["code"] == "ind_03"
        assert ind["data_status"] == "pending_source"


def test_sessions_crud_search_and_batch_delete(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, debug_trace=True))
    with TestClient(app) as client:
        # Create 3 sessions
        s1 = client.post("/api/v1/sessions", json={"title": "天河区在矫分析"}).json()
        s2 = client.post("/api/v1/sessions", json={"title": "定位预警排查"}).json()
        s3 = client.post("/api/v1/sessions", json={"title": "新对话"}).json()
        assert s1["id"].startswith("s_")

        # Add a chat message to s3 so content search can match it
        r_chat = client.post(
            "/api/v1/chat/stream",
            json={"session_id": s3["id"], "question": "本月调查评估概况与委托来源", "debug_trace": True},
        )
        assert r_chat.status_code == 200

        # List all
        listed = client.get("/api/v1/sessions").json()["items"]
        assert len(listed) == 3

        # Search by title
        by_title = client.get("/api/v1/sessions", params={"q": "天河", "scope": "title"}).json()["items"]
        assert len(by_title) == 1
        assert by_title[0]["id"] == s1["id"]

        # Search by content
        by_content = client.get("/api/v1/sessions", params={"q": "委托来源", "scope": "content"}).json()["items"]
        assert len(by_content) == 1
        assert by_content[0]["id"] == s3["id"]

        # Rename s2
        renamed = client.patch(f"/api/v1/sessions/{s2['id']}", json={"title": "南沙区定位预警"}).json()
        assert renamed["title"] == "南沙区定位预警"

        # Get detail
        detail = client.get(f"/api/v1/sessions/{s3['id']}").json()
        assert len(detail["messages"]) == 2
        assert detail["messages"][1]["card"] is not None
        assert detail["messages"][1]["traces"] is not None

        # Single delete
        del_r = client.delete(f"/api/v1/sessions/{s1['id']}")
        assert del_r.status_code == 200
        assert client.get(f"/api/v1/sessions/{s1['id']}").status_code == 404

        # Batch delete remaining 2
        batch_r = client.post("/api/v1/sessions/batch-delete", json={"ids": [s2["id"], s3["id"]]})
        assert batch_r.status_code == 200
        assert batch_r.json()["deleted_count"] == 2
        assert len(client.get("/api/v1/sessions").json()["items"]) == 0


def test_chat_stream_sse_context_inheritance_and_no_llm_graceful_fallback(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, debug_trace=True))
    with TestClient(app) as client:
        # Turn 1: asks about 天河区 本月
        r1 = client.post(
            "/api/v1/chat/stream",
            json={"question": "天河区本月在矫概况和排名", "debug_trace": True},
        )
        assert r1.status_code == 200
        events1 = _parse_sse(r1.text)
        types1 = [e["type"] for e in events1]
        assert types1[0] == "meta"
        assert "stage" in types1
        assert "trace" in types1
        assert "delta" in types1
        assert "card" in types1
        assert types1[-1] == "done"

        sid = events1[0]["session_id"]
        done1 = events1[-1]
        assert done1["context"]["org_name"] == "天河区"

        # Turn 2: follow-up without mentioning district or time -> must inherit 天河区!
        r2 = client.post(
            "/api/v1/chat/stream",
            json={"session_id": sid, "question": "那日常监管情况呢？", "debug_trace": True},
        )
        events2 = _parse_sse(r2.text)
        done2 = events2[-1]
        assert done2["context"]["org_name"] == "天河区"
        complete_traces = [e for e in events2 if e["type"] == "trace" and e["step"] == "complete_question"]
        assert complete_traces
        assert "天河区" in complete_traces[0]["detail"]["rewritten_question"]

        # Turn 3: ad-hoc open Text-to-SQL with no LLM_API_KEY -> graceful notice + recalled tables
        r3 = client.post(
            "/api/v1/chat/stream",
            json={"session_id": sid, "question": "按月统计近6个月月度考核达标率和平均学习时长", "debug_trace": True},
        )
        events3 = _parse_sse(r3.text)
        card3 = next(e["card"] for e in events3 if e["type"] == "card")
        assert "LLM API Key" in (card3.get("notice") or "")
        assert any(e["type"] == "trace" and e["step"] == "retrieve_semantic" for e in events3)


def test_debug_trace_false_completely_blocks_trace_and_sql(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, debug_trace=False))
    with TestClient(app) as client:
        # Even if client sends debug_trace=True, server DEBUG_TRACE=False MUST override it!
        r = client.post(
            "/api/v1/chat/stream",
            json={"question": "按月统计近6个月月度考核达标率", "debug_trace": True},
        )
        assert r.status_code == 200
        events = _parse_sse(r.text)
        meta = events[0]
        assert meta["type"] == "meta"
        assert meta["debug_trace"] is False
        assert not any(e["type"] == "trace" for e in events)
        assert "SELECT " not in r.text

        # Persisted session detail MUST NOT expose traces either
        detail = client.get(f"/api/v1/sessions/{meta['session_id']}").json()
        for msg in detail["messages"]:
            assert msg["traces"] is None


def test_person_location_not_found_and_homonym_disambiguation(tmp_path: Path) -> None:
    app = create_app(_make_settings(tmp_path, debug_trace=True, db_configured=True))
    with TestClient(app) as client:
        container = app.state.container

        # Mock DB execute_readonly for deterministic person lookup tests
        def fake_execute(sql: str, params: dict[str, Any] | None = None, timeout_sec: int | None = None):
            p = params or {}
            if "MAX(time)" in sql:
                return QueryExecutionResult(["max_d"], [{"max_d": "2026-12-22"}], 1, 2)
            if "FROM t_sj_prisonerinfo" in sql and p.get("exact_name") == "无此人":
                return QueryExecutionResult(["id"], [], 0, 3)
            if "FROM t_sj_prisonerinfo" in sql and p.get("exact_name") == "张三":
                return QueryExecutionResult(
                    ["id", "SQJZRYBH", "real_name", "is_del", "correction_status", "district_name", "office_name"],
                    [
                        {
                            "id": 101,
                            "SQJZRYBH": "44010620260001",
                            "real_name": "张三",
                            "is_del": 0,
                            "correction_status": "11",
                            "district_name": "天河区",
                            "office_name": "林和司法所",
                        },
                        {
                            "id": 102,
                            "SQJZRYBH": "44011520260002",
                            "real_name": "张三",
                            "is_del": 0,
                            "correction_status": "11",
                            "district_name": "南沙区",
                            "office_name": "南沙司法所",
                        },
                    ],
                    2,
                    4,
                )
            return QueryExecutionResult([], [], 0, 1)

        container.db.execute_readonly = fake_execute  # type: ignore[method-assign]

        # 1. Not found -> explicit notice, never falls back to citywide
        r_nf = client.post(
            "/api/v1/chat/stream",
            json={"question": "查询无此人的日常定位情况", "debug_trace": True},
        )
        card_nf = next(e["card"] for e in _parse_sse(r_nf.text) if e["type"] == "card")
        assert "查无此人" in (card_nf.get("notice") or "")
        assert card_nf["blocks"] == []

        # 2. Homonym -> disambiguation_options returned (unmasked by default when MASK_PII=false)
        r_dup = client.post(
            "/api/v1/chat/stream",
            json={"question": "张三近一个月的日常定位情况和打卡明细", "debug_trace": True},
        )
        card_dup = next(e["card"] for e in _parse_sse(r_dup.text) if e["type"] == "card")
        opts = card_dup.get("disambiguation_options") or []
        assert len(opts) == 2
        assert "张三" in opts[0]["label"]
        assert "44010620260001" in opts[0]["label"]
        assert "44010620260001" in opts[0]["prompt"]

        # 3. Long test name "查无此人测试甲近一个月定位" -> must hit personal lookup not_found, NOT citywide
        r_long_nf = client.post(
            "/api/v1/chat/stream",
            json={"question": "查无此人测试甲近一个月定位", "debug_trace": True},
        )
        card_long_nf = next(e["card"] for e in _parse_sse(r_long_nf.text) if e["type"] == "card")
        assert "查无此人" in (card_long_nf.get("notice") or "")
        assert "查无此人测试甲" in card_long_nf["title"]
        assert card_long_nf["blocks"] == []

    # 4. When MASK_PII=true, homonym label is masked
    app_masked = create_app(_make_settings(tmp_path / "masked", debug_trace=True, db_configured=True, mask_pii=True))
    with TestClient(app_masked) as client_m:
        client_m.app.state.container.db.execute_readonly = fake_execute  # type: ignore[method-assign]
        r_m = client_m.post(
            "/api/v1/chat/stream",
            json={"question": "张三近一个月的日常定位情况和打卡明细", "debug_trace": True},
        )
        card_m = next(e["card"] for e in _parse_sse(r_m.text) if e["type"] == "card")
        opts_m = card_m.get("disambiguation_options") or []
        assert "张*" in opts_m[0]["label"]
        assert "4401****0001" in opts_m[0]["label"]


def test_extract_person_edge_cases() -> None:
    from app.semantic.themes import extract_person

    assert extract_person("查无此人测试甲近一个月定位") == ("查无此人测试甲", None)
    assert extract_person("查询张近一个月定位") == ("张", None)
    assert extract_person("查询测试近一个月定位") == ("测试", None)
    assert extract_person("张三近一个月的日常定位情况和打卡明细") == ("张三", None)
    assert extract_person("查询编号 44010620260001 的日常定位情况") == (None, "44010620260001")
    assert extract_person("帮我统计各区外出请假超过3天的人员数量对比") == (None, None)
    assert extract_person("本月定位预警概况和各区定位明细") == (None, None)
    assert extract_person("天河区本月定位情况") == (None, None)


def test_wave3_regressions_session_title_lock_trace_gate_and_sql_alignment(tmp_path: Path) -> None:
    """Verify session title lock, per-request debug_trace=false persistence, overview/indicator SQL alignment, and pure scope_note."""
    app = create_app(_make_settings(tmp_path, debug_trace=True, db_configured=True))
    with TestClient(app) as client:
        container = app.state.container
        recorded: list[tuple[str, dict[str, Any]]] = []

        def fake_execute(sql: str, params: dict[str, Any] | None = None, timeout_sec: int | None = None):
            recorded.append((sql, dict(params or {})))
            if "MAX(time)" in sql:
                return QueryExecutionResult(["max_d"], [{"max_d": "2026-12-22"}], 1, 1)
            return QueryExecutionResult([], [], 0, 1)

        container.db.execute_readonly = fake_execute  # type: ignore[method-assign]

        # 1. Session title lock + per-request debug_trace=false persistence gate
        r1 = client.post(
            "/api/v1/chat/stream",
            json={"question": "天河区本月在矫概况", "debug_trace": True},
        )
        sid = _parse_sse(r1.text)[0]["session_id"]

        r2 = client.post(
            "/api/v1/chat/stream",
            json={"session_id": sid, "question": "那日常监管情况呢？", "debug_trace": False},
        )
        ev2 = _parse_sse(r2.text)
        assert not any(e["type"] == "trace" for e in ev2)
        detail = client.get(f"/api/v1/sessions/{sid}").json()
        assert detail["title"] == "天河区本月在矫概况"  # locked from Turn 1!
        assert detail["messages"][1]["traces"] is not None  # Turn 1 had debug_trace=true
        assert detail["messages"][3]["traces"] is None      # Turn 2 had debug_trace=false

        card2 = next(e["card"] for e in ev2 if e["type"] == "card")
        assert "t_sj_" not in card2["scope_note"]
        assert "isDel" not in card2["scope_note"]

        # 2. Overview reduced_cnt upper bound & indicator ind_01/ind_02 SQL checks
        recorded.clear()
        client.get("/api/v1/overview")
        assert any("<= CONCAT(:end_date" in sql and "reduced_cnt" in sql for sql, _ in recorded)

        recorded.clear()
        client.get("/api/v1/themes/indicator", params={"code": "ind_01"})
        assert any("TIMESTAMPDIFF(YEAR, p.birth" in sql and "s.CSRQ" in sql for sql, _ in recorded)

        recorded.clear()
        client.get("/api/v1/themes/indicator", params={"code": "ind_02"})
        assert any("t_sj_terminal_dict" in sql and "WHCD" in sql for sql, _ in recorded)


def test_all_live_themes_and_indicators_pass_sql_guard(tmp_path: Path) -> None:
    """Ensure every SQL template in ThemeExecutor (overview, indicators, legacy helpers) passes SqlGuard AST validation cleanly."""
    from app.semantic.themes import QueryFilters

    app = create_app(_make_settings(tmp_path, debug_trace=True, db_configured=True))
    with TestClient(app) as client:
        container = app.state.container
        executed_sqls: list[str] = []

        def fake_execute(sql: str, params: dict[str, Any] | None = None, timeout_sec: int | None = None):
            executed_sqls.append(sql)
            if "MAX(time)" in sql:
                return QueryExecutionResult(["max_d"], [{"max_d": "2026-12-22"}], 1, 1)
            if "SQJZRYBH" in sql:
                return QueryExecutionResult(
                    ["id", "SQJZRYBH", "real_name", "is_del", "correction_status", "district_name", "office_name"],
                    [
                        {
                            "id": 101,
                            "SQJZRYBH": "44010620260001",
                            "real_name": "李明",
                            "is_del": 0,
                            "correction_status": "11",
                            "district_name": "天河区",
                            "office_name": "林和司法所",
                        }
                    ],
                    1,
                    1,
                )
            return QueryExecutionResult([], [], 0, 1)

        container.db.execute_readonly = fake_execute  # type: ignore[method-assign]

        # Overview
        r_ov = client.get("/api/v1/overview")
        assert r_ov.status_code == 200

        # All live-backed indicators
        for code in ("ind_01", "ind_02", "ind_06", "ind_07", "ind_08", "ind_48"):
            r_ind = client.get("/api/v1/themes/indicator", params={"code": code, "org_name": "天河区"})
            assert r_ind.status_code == 200
            assert r_ind.json()["data_status"] in ("live", "partial")

        # Directly verify ThemeExecutor SQL templates pass SqlGuard cleanly
        filters = QueryFilters(org_name="天河区", start_date="2026-12-01", end_date="2026-12-22", time_label="2026-12-01 至 2026-12-22")
        for tid in ("overview", "portrait", "change", "supervision", "location", "risk"):
            card, traces = container.themes.execute_theme(tid, "测试", filters)
            assert card is not None
            assert not any(t.status == "error" for t in traces)

        assert len(executed_sqls) >= 20


def test_open_text2sql_self_repair_and_echarts_recommendation(tmp_path: Path) -> None:
    """Verify V2 single-candidate SQL self-repair loop fixes guard errors and builds line chart + table."""
    from app.llm.client import ReasoningResponse

    settings = _make_settings(tmp_path, debug_trace=True, db_configured=True)
    settings.llm_api_key = "test-mock-key-for-unit-test"
    app = create_app(settings)
    with TestClient(app) as client:
        container = app.state.container
        reasoning_calls = {"count": 0}

        def fake_fast_json(system: str, user: str, max_tokens: int = 900):
            if "意图理解" in system:
                return {
                    "intent": "data_query",
                    "rewritten_question": "按月统计近6个月月度考核达标率",
                    "complexity": "simple",
                    "tables": ["t_sj_prisonerinfo_detail"],
                    "entities": {"person_names": [], "person_codes": [], "org_names": [], "dict_keywords": []},
                    "time_range": {"explicit": False, "label": "近6个月", "is_all_time": False},
                    "is_indicator_distribution": False,
                }, 5
            return {
                "title": "近6个月月度考核达标趋势",
                "scope_note": "统计近6个月社区矫正对象月度考核人数变化。",
                "summary": "近3个月考核人数由80人增长至89人，整体呈稳步上升趋势。",
                "kpi_highlights": [{"label": "最新月份人数", "value": "89", "unit": "人", "tone": "default"}],
                "chart_preference": "line",
                "suggestions": ["查看各区达标率对比", "查看平均学习时长趋势", "查看未达标人员主要失分项"],
            }, 6

        def fake_reasoning(system: str, user: str, max_tokens: int = 2048) -> ReasoningResponse:
            reasoning_calls["count"] += 1
            if reasoning_calls["count"] == 1:
                return ReasoningResponse(
                    content=(
                        "<reasoning>首次查询月度考核达标人数</reasoning>"
                        "<sql>SELECT time AS 月份, COUNT(*) AS 人数 FROM T_SJ_PRISONERINFO_DETAIL GROUP BY 月份</sql>"
                    ),
                    reasoning_content="深度思考：需要按月统计考核人数",
                    latency_ms=10,
                )
            return ReasoningResponse(
                content=(
                    "<reasoning>已将表名修正为精确小写 t_sj_prisonerinfo_detail</reasoning>"
                    "<sql>SELECT time AS 月份, COUNT(*) AS 人数 FROM t_sj_prisonerinfo_detail WHERE JSON_VALID(json) = 1 GROUP BY 月份 ORDER BY 月份 DESC LIMIT 6</sql>"
                ),
                reasoning_content="深度思考：表名大小写修正为 t_sj_prisonerinfo_detail",
                latency_ms=10,
            )

        def fake_execute(sql: str, params: dict[str, Any] | None = None, timeout_sec: int | None = None):
            if "MAX(time)" in sql:
                return QueryExecutionResult(["max_d"], [{"max_d": "2026-12-22"}], 1, 1)
            return QueryExecutionResult(
                ["月份", "人数"],
                [
                    {"月份": "2026-12", "人数": 89},
                    {"月份": "2026-11", "人数": 85},
                    {"月份": "2026-10", "人数": 80},
                ],
                3,
                5,
            )

        container.llm.call_fast_json = fake_fast_json  # type: ignore[method-assign]
        container.llm.call_reasoning = fake_reasoning  # type: ignore[method-assign]
        container.db.execute_readonly = fake_execute  # type: ignore[method-assign]

        r = client.post(
            "/api/v1/chat/stream",
            json={"question": "按月统计近6个月月度考核达标率", "debug_trace": True},
        )
        assert r.status_code == 200
        events = _parse_sse(r.text)
        assert reasoning_calls["count"] == 2
        assert any(e["type"] == "trace" and e["step"] == "repair_sql" and e["status"] == "repaired" for e in events)
        card = next(e["card"] for e in events if e["type"] == "card")
        assert card["data_status"] == "live"
        block_types = [b["type"] for b in card["blocks"]]
        assert "kpi_grid" in block_types
        assert "echarts" in block_types
        assert "table" in block_types
        echarts_blk = next(b for b in card["blocks"] if b["type"] == "echarts")
        assert echarts_blk["chart_type"] == "line"


def test_wave4_routing_all_time_duration_semantics_and_single_row_chart(tmp_path: Path) -> None:
    """Verify #41 fixes: Q1-Q5 route to text2sql, all-time parsing, leave duration examples, single-row chart logic."""
    import datetime as dt
    from app.agent.graph import recommend_echarts_block
    from app.semantic.themes import extract_time_range

    # 1. All-time expressions return (None, None, "历史累计")
    anchor = dt.date(2026, 12, 22)
    for phrase in ("历史上已解矫人数", "历年移出统计", "累计请假次数", "全部在矫记录"):
        parsed = extract_time_range(phrase, anchor)
        assert parsed == (None, None, "历史累计"), f"Failed on phrase: {phrase}"

    # 2. Single-row chart recommendation: never 1-point line chart
    single_multi = recommend_echarts_block(
        ["stat_month", "total_cnt", "pass_cnt", "fail_cnt"],
        [{"stat_month": "2026-11", "total_cnt": 109, "pass_cnt": 5, "fail_cnt": 104}],
        title="月度考核",
    )
    assert single_multi is not None
    assert single_multi["chart_type"] == "bar"
    assert len(single_multi["series"][0]["data"]) == 3

    single_scalar = recommend_echarts_block(
        ["stat_month", "total_cnt"],
        [{"stat_month": "2026-11", "total_cnt": 109}],
        title="单指标",
    )
    assert single_scalar is None

    # Multi-row skips *_id / *_code columns when choosing numeric Y-axis metric and localizes to Chinese
    id_skip_chart = recommend_echarts_block(
        ["leave_record_id", "leave_type", "leave_hours"],
        [
            {"leave_record_id": 399, "leave_type": "普通外出", "leave_hours": 192.0},
            {"leave_record_id": 495, "leave_type": "经常性跨市", "leave_hours": 72.0},
        ],
        title="请假时长排行",
    )
    assert id_skip_chart is not None
    assert id_skip_chart["y_field"] == "请假时长（小时）"
    assert id_skip_chart["series"][0]["name"] == "请假时长（小时）"
    assert id_skip_chart["series"][0]["data"][0]["value"] == 192.0


def test_wave5_strict_llm_routing_and_full_chinese_localization(tmp_path: Path) -> None:
    """Verify #56 fixes: freeform queries never hijacked when LLM configured; 100% Chinese headers/enums/grouped-bar/summary."""
    import re
    from app.agent.graph import (
        build_text2sql_summary,
        localize_cell_value,
        localize_column_label,
        localize_query_result,
        recommend_echarts_block,
    )

    # 1. Localization unit checks
    assert localize_column_label("cnt") == "数量"
    assert localize_column_label("total_cnt") == "总人数"
    assert localize_column_label("org_area") == "所属区县"
    assert localize_column_label("时长_小时") == "时长（小时）"
    assert re.search(r"[\u4e00-\u9fff]", localize_column_label("totally_unknown_xyz", is_numeric=True))
    assert re.search(r"[\u4e00-\u9fff]", localize_column_label("totally_unknown_abc", is_numeric=False))

    assert localize_cell_value("NORMAL_EXPIRE") == "正常期满解矫"
    assert localize_cell_value("TRANSFER") == "执行地变更移出"
    assert localize_cell_value("TERMINATE") == "终止矫正"
    assert localize_cell_value("SUSPEND") == "中止矫正"
    assert localize_cell_value("PASS") == "达标"
    assert localize_cell_value("FAIL") == "未达标"
    assert localize_cell_value("UNKNOWN") == "未分类"
    assert localize_cell_value(None, is_numeric_col=False) == "未填写"

    # 2. Multi-dimensional 3-column SPARSE result (missing cell ('白云区', '特殊管理')) -> grouped multi-series bar chart
    cols = ["org_area", "manage_level", "cnt"]
    raw_rows = [
        {"org_area": "天河区", "manage_level": "普通管理", "cnt": 16},
        {"org_area": "天河区", "manage_level": "特殊管理", "cnt": 3},
        {"org_area": "白云区", "manage_level": "普通管理", "cnt": 8},
    ]
    zh_labels, loc_rows, col_map = localize_query_result(cols, raw_rows)
    assert zh_labels == ["所属区县", "管理级别", "数量"]
    grouped_chart = recommend_echarts_block(cols, loc_rows, title="各区管理级别分布", col_labels=col_map)
    assert grouped_chart is not None
    assert grouped_chart["chart_type"] in ("bar", "grouped_bar")
    assert grouped_chart["x_field"] == "所属区县"
    assert grouped_chart["y_field"] == "数量"
    assert [s["name"] for s in grouped_chart["series"]] == ["普通管理", "特殊管理"]
    # Verify missing ('白云区', '特殊管理') cleanly fills 0 instead of raising KeyError
    special_series = next(s for s in grouped_chart["series"] if s["name"] == "特殊管理")
    assert {"name": "白云区", "value": 0} in special_series["data"]

    summary = build_text2sql_summary(cols, loc_rows, col_map)
    assert "天河区" in summary and "16" in summary

    # 3. V2 unified LLM pipeline: ALL freeform & topic questions go through LLM + Chinese localization!
    from app.llm.client import ReasoningResponse

    settings = _make_settings(tmp_path, debug_trace=True, db_configured=True)
    settings.llm_api_key = "test-mock-key-for-routing"
    app = create_app(settings)
    with TestClient(app) as client:
        container = app.state.container

        def fake_fast_json(system: str, user: str, max_tokens: int = 900):
            if "意图理解" in system:
                is_ind = "指标分布" in user or "文化程度的数量和占比" in user
                return {
                    "intent": "data_query",
                    "rewritten_question": user.split("【本轮用户提问】")[-1].strip(),
                    "complexity": "simple",
                    "tables": ["t_sj_prisonerinfo"],
                    "entities": {"person_names": [], "person_codes": [], "org_names": [], "dict_keywords": []},
                    "time_range": {"explicit": False, "label": "历史累计", "is_all_time": True},
                    "is_indicator_distribution": is_ind,
                    "indicator_code": "ind_02" if is_ind else None,
                }, 4
            return {
                "title": "历史解除矫正原因分布",
                "scope_note": "统计全市历史上已期满、移出及终止矫正对象分布。",
                "summary": "共统计 54 名已解除或终止矫正对象，其中正常期满解矫 36 人占比最高。",
                "kpi_highlights": [{"label": "总人数", "value": "54", "unit": "人", "tone": "default"}],
                "chart_preference": "donut",
                "suggestions": ["查看各区解矫人数对比", "查看执行地变更类型分布", "查看当前在矫人数排名"],
            }, 5

        def fake_reasoning(system: str, user: str, max_tokens: int = 2048) -> ReasoningResponse:
            return ReasoningResponse(
                content=(
                    "<reasoning>测试生成查询</reasoning>"
                    "<sql>SELECT COALESCE(end_type, 'UNKNOWN') AS end_type, COUNT(*) AS cnt "
                    "FROM t_sj_prisonerinfo WHERE is_del = 1 GROUP BY end_type LIMIT 10</sql>"
                ),
                reasoning_content="思考：使用 is_del = 1 统计历史解矫",
                latency_ms=8,
            )

        def fake_execute(sql: str, params: dict[str, Any] | None = None, timeout_sec: int | None = None):
            if "MAX(time)" in sql:
                return QueryExecutionResult(["max_d"], [{"max_d": "2026-12-22"}], 1, 1)
            return QueryExecutionResult(
                ["end_type", "cnt"],
                [
                    {"end_type": "NORMAL_EXPIRE", "cnt": 36},
                    {"end_type": "TRANSFER", "cnt": 16},
                    {"end_type": "TERMINATE", "cnt": 2},
                ],
                3,
                2,
            )

        container.llm.call_fast_json = fake_fast_json  # type: ignore[method-assign]
        container.llm.call_reasoning = fake_reasoning  # type: ignore[method-assign]
        container.db.execute_readonly = fake_execute  # type: ignore[method-assign]

        for q in (
            "按罪名统计当前在矫人数排名前 8 的罪名及各自人数",
            "本月天河区在矫概况和各司法所排名",
            "查询历史上状态变更申请中移出、中止、终止各自的数量对比",
        ):
            r = client.post("/api/v1/chat/stream", json={"question": q, "debug_trace": True})
            assert r.status_code == 200
            ev = _parse_sse(r.text)
            card = next(e["card"] for e in ev if e["type"] == "card")
            tbl_blk = next(b for b in card["blocks"] if b["type"] == "table")
            assert [c["label"] for c in tbl_blk["columns"]] == ["结束类型", "数量"]
            assert tbl_blk["rows"][0]["end_type"] == "正常期满解矫"
            assert tbl_blk["rows"][1]["end_type"] == "执行地变更移出"
            assert tbl_blk["rows"][2]["end_type"] == "终止矫正"
            assert "正常期满解矫" in card["summary"]

        # Exact preset prompt hits fast-path without invoking LLM
        r_preset = client.post("/api/v1/chat/stream", json={"question": "本月在矫概况和各区在矫排名", "debug_trace": True})
        assert r_preset.status_code == 200
        ev_preset = _parse_sse(r_preset.text)
        assert any(
            e["type"] == "trace" and e["step"] == "complete_question" and e["detail"].get("theme_id") == "overview"
            for e in ev_preset
        )

        # Indicator distribution still renders indicator_selector dropdown!
        r_ind = client.post(
            "/api/v1/chat/stream",
            json={"question": "本月危险性评估指标：文化程度的数量和占比", "debug_trace": True},
        )
        card_ind = next(e["card"] for e in _parse_sse(r_ind.text) if e["type"] == "card")
        assert any(b["type"] == "indicator_selector" for b in card_ind["blocks"])


def test_wave6_universal_time_person_extraction_and_no_citywide_fallback(tmp_path: Path) -> None:
    """Verify #69 + V2 Value Linking: relative time parsing, person extraction with spaces, exact-match priority, and anchor date prompt injection."""
    import datetime as dt
    from app.agent.graph import _has_unknown_residual_entity
    from app.llm.client import ReasoningResponse
    from app.semantic.themes import extract_person, extract_time_range, strip_time_expressions

    anchor = dt.date(2026, 12, 22)

    # 1. Universal Chinese relative/single-day time parsing
    assert extract_time_range("张三近3天打卡情况", anchor) == ("2026-12-20", "2026-12-22", "2026-12-20 至 2026-12-22")
    assert extract_time_range("鲁唐翠近三天打卡情况怎么样", anchor) == ("2026-12-20", "2026-12-22", "2026-12-20 至 2026-12-22")
    assert extract_time_range("昨天鲁唐翠有没有缺卡", anchor) == ("2026-12-21", "2026-12-21", "2026-12-21 至 2026-12-21")
    assert extract_time_range("前天定位异常", anchor) == ("2026-12-20", "2026-12-20", "2026-12-20 至 2026-12-20")
    assert extract_time_range("今天在矫人数", anchor) == ("2026-12-22", "2026-12-22", "2026-12-22 至 2026-12-22")
    assert extract_time_range("近两周打卡记录", anchor) == ("2026-12-09", "2026-12-22", "2026-12-09 至 2026-12-22")
    assert extract_time_range("近3个月请假", anchor) == ("2026-09-23", "2026-12-22", "2026-09-23 至 2026-12-22")
    assert "近3天" not in strip_time_expressions("鲁唐翠近3天打卡情况怎么样")

    # 2. Robust person extraction
    assert extract_person("张三近3天打卡情况") == ("张三", None)
    assert extract_person("鲁唐翠近3天打卡情况怎么样") == ("鲁唐翠", None)
    assert extract_person("鲁唐翠 近3天打卡情况怎么样") == ("鲁唐翠", None)
    assert extract_person("查询 鲁唐翠 定位") == ("鲁唐翠", None)
    assert extract_person("昨天鲁唐翠打卡情况") == ("鲁唐翠", None)
    assert extract_person("最近3天鲁唐翠有没有缺卡") == ("鲁唐翠", None)
    assert extract_person("鲁唐翠最近请假记录") == ("鲁唐翠", None)
    assert extract_person("鲁唐翠的月度考核情况") == ("鲁唐翠", None)
    assert extract_person("鲁唐翠怎么回事", known_names=["鲁唐翠"]) == ("鲁唐翠", None)
    assert _has_unknown_residual_entity("某个未知姓名 定位情况") is True

    # 3. End-to-end V2 SSE verification with mocked DB + dual-tier LLM
    settings = _make_settings(tmp_path, debug_trace=True, db_configured=True)
    settings.llm_api_key = "test-mock-key-wave6"
    app = create_app(settings)
    with TestClient(app) as client:
        container = app.state.container
        captured_prompts: list[str] = []

        def fake_fast_json(system: str, user: str, max_tokens: int = 900):
            if "意图理解" in system:
                q_line = user.split("【本轮用户提问】")[-1].strip()
                nm, _ = extract_person(q_line)
                return {
                    "intent": "data_query",
                    "rewritten_question": q_line,
                    "complexity": "simple",
                    "tables": ["t_sj_prisonerinfo", "t_sj_localinfo_check", "t_sj_leave_record"],
                    "entities": {"person_names": [nm] if nm else [], "person_codes": [], "org_names": [], "dict_keywords": []},
                    "time_range": {"explicit": False, "label": "全部可用周期", "is_all_time": False},
                    "is_indicator_distribution": False,
                }, 3
            return {
                "title": "个人记录查询结果",
                "scope_note": "基于实时业务数据统计该矫正对象记录。",
                "summary": "已精准定位该矫正对象并完成实时记录检索。",
                "kpi_highlights": [],
                "chart_preference": "none",
                "suggestions": ["查看该对象近期请假记录"],
            }, 3

        def fake_reasoning(system: str, user: str, max_tokens: int = 2048) -> ReasoningResponse:
            captured_prompts.append(user)
            return ReasoningResponse(
                content=(
                    "<reasoning>按探查到的精确 id=201 查请假或打卡</reasoning>"
                    "<sql>SELECT lr.leave_type AS 请假类型, lr.duration AS 时长 "
                    "FROM t_sj_leave_record lr WHERE lr.`delete` = 0 AND lr.prisoner_id = 201 LIMIT 10</sql>"
                ),
                reasoning_content="已锁定主键 id=201",
                latency_ms=5,
            )

        def fake_execute(sql: str, params: dict[str, Any] | None = None, timeout_sec: int | None = None):
            p = params or {}
            if "MAX(time)" in sql:
                return QueryExecutionResult(["max_d"], [{"max_d": "2026-12-22"}], 1, 1)
            if "FROM t_sj_prisonerinfo" in sql and p.get("exact_name") == "张三":
                return QueryExecutionResult(["id"], [], 0, 1)
            if "FROM t_sj_prisonerinfo" in sql and p.get("exact_name") == "鲁唐翠":
                return QueryExecutionResult(
                    ["id", "SQJZRYBH", "real_name", "is_del", "correction_status", "district_name", "office_name"],
                    [
                        {
                            "id": 201,
                            "SQJZRYBH": "44010620260201",
                            "real_name": "鲁唐翠",
                            "is_del": 0,
                            "correction_status": "11",
                            "district_name": "天河区",
                            "office_name": "林和司法所",
                        },
                        {
                            "id": 202,
                            "SQJZRYBH": "44010620260202",
                            "real_name": "鲁唐翠测试",
                            "is_del": 0,
                            "correction_status": "11",
                            "district_name": "天河区",
                            "office_name": "林和司法所",
                        },
                    ],
                    2,
                    1,
                )
            if "t_sj_leave_record" in sql:
                return QueryExecutionResult(["请假类型", "时长"], [{"请假类型": "普通外出", "时长": "24小时"}], 1, 1)
            return QueryExecutionResult([], [], 0, 1)

        container.llm.call_fast_json = fake_fast_json  # type: ignore[method-assign]
        container.llm.call_reasoning = fake_reasoning  # type: ignore[method-assign]
        container.db.execute_readonly = fake_execute  # type: ignore[method-assign]

        # Case A: "张三近3天打卡情况" -> exact person_name="张三", 3-day window, explicit not_found
        r_a = client.post("/api/v1/chat/stream", json={"question": "张三近3天打卡情况", "debug_trace": True})
        ev_a = _parse_sse(r_a.text)
        card_a = next(e["card"] for e in ev_a if e["type"] == "card")
        assert card_a["title"] == "未检索到矫正对象「张三」"
        assert "2026-12-20 至 2026-12-22" in card_a["meta"]

        # Case B & C: "鲁唐翠近3天打卡情况怎么样" & "鲁唐翠 近3天打卡情况怎么样" -> ValueLinker exact-match resolves id=201
        for q in ("鲁唐翠近3天打卡情况怎么样", "鲁唐翠 近3天打卡情况怎么样"):
            captured_prompts.clear()
            r_b = client.post("/api/v1/chat/stream", json={"question": q, "debug_trace": True})
            ev_b = _parse_sse(r_b.text)
            assert captured_prompts
            assert "t_sj_prisonerinfo.id = 201" in captured_prompts[-1]
            assert "2026-12-20 至 2026-12-22" in captured_prompts[-1]

        # Case D: "鲁唐翠最近请假记录" -> no forced monthly time filter, injects anchor_date=2026-12-22 & id=201
        captured_prompts.clear()
        r_d = client.post("/api/v1/chat/stream", json={"question": "鲁唐翠最近请假记录", "debug_trace": True})
        assert r_d.status_code == 200
        assert captured_prompts
        assert "2026-12-22" in captured_prompts[-1]
        assert "t_sj_prisonerinfo.id = 201" in captured_prompts[-1]
        assert "请勿强行加当月时间截断" in captured_prompts[-1]


