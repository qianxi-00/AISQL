"""Automated benchmark runner for the 64-case AISQL V2 devil evaluation suite.

Usage:
    cd backend
    uv run python eval/run_benchmark.py
    uv run python eval/run_benchmark.py --limit 10 --category "多表" --output eval/report_latest
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import yaml

# Ensure backend/ is importable when invoked as `python eval/run_benchmark.py`
BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.config import get_settings  # noqa: E402
from app.container import AppContainer  # noqa: E402

_EN_LEAK_RE = re.compile(
    r"\b(?:NORMAL_EXPIRE|TRANSFER|TERMINATE|SUSPEND|SOCIAL_PENDING|RECEIVE_PENDING|"
    r"org_area|org_name|district_name|manage_level|end_type|leave_type|total_cnt|pass_cnt|fail_cnt|cnt)\b"
)
_PURE_ASCII_HEADER_RE = re.compile(r"^[A-Za-z0-9_ -]+$")


def _infer_actual_intent(state: dict[str, Any]) -> str:
    if state.get("guard_blocked_reason"):
        return "guard_blocked"
    vl = state.get("value_link")
    if vl is not None:
        if vl.person_status == "ambiguous":
            return "disambiguation"
        if vl.person_status == "not_found":
            return "not_found"
    plan = state.get("intent_plan")
    if plan is not None:
        if plan.intent == "missing_source":
            return "missing_source"
        if plan.intent == "clarify":
            return "clarify"
        if plan.intent == "chitchat":
            return "chitchat"
        if plan.intent == "out_of_scope":
            return "out_of_scope"
    # Check if SQL guard blocked during generation
    for tr in state.get("traces") or []:
        if tr.step in ("validate_sql", "judge_select") and tr.status == "error":
            err = str((tr.detail or {}).get("error") or "")
            if any(k in err for k in ("护栏", "拦截", "白名单", "禁止", "只读")):
                return "guard_blocked"
    return "data_query"


def _detect_english_leaks(card_dict: dict[str, Any] | None) -> list[str]:
    if not card_dict:
        return []
    leaks: list[str] = []
    for blk in card_dict.get("blocks") or []:
        btype = blk.get("type")
        if btype == "table":
            for col in blk.get("columns") or []:
                lbl = str(col.get("label") or "").strip()
                if lbl and _PURE_ASCII_HEADER_RE.match(lbl):
                    leaks.append(f"table.header:{lbl}")
            for row in (blk.get("rows") or [])[:20]:
                for v in row.values():
                    if isinstance(v, str) and _EN_LEAK_RE.search(v):
                        leaks.append(f"table.cell:{v[:32]}")
        elif btype == "echarts":
            for s in blk.get("series") or []:
                sname = str(s.get("name") or "").strip()
                if sname and _PURE_ASCII_HEADER_RE.match(sname):
                    leaks.append(f"chart.series:{sname}")
                for pt in (s.get("data") or [])[:20]:
                    pname = str(pt.get("name") or "").strip()
                    if pname and _EN_LEAK_RE.search(pname):
                        leaks.append(f"chart.label:{pname[:32]}")
    return list(dict.fromkeys(leaks))


def _evaluate_turn(
    question: str,
    expect: dict[str, Any],
    state: dict[str, Any],
    elapsed_ms: int,
) -> dict[str, Any]:
    actual_intent = _infer_actual_intent(state)
    sql = str(state.get("sql") or "")
    rows = state.get("rows") or []
    traces = state.get("traces") or []
    card = state.get("card")
    card_dict = card.model_dump() if card is not None else None

    used_tables: set[str] = set(state.get("retrieved_tables") or [])
    for tr in traces:
        for t in (tr.detail or {}).get("tables") or []:
            used_tables.add(str(t))

    used_dual = any(tr.step == "judge_select" for tr in traces)
    repaired = any(tr.step == "repair_sql" and tr.status == "repaired" for tr in traces)
    sql_executable = bool(sql and not state.get("last_error"))

    failures: list[str] = []
    exp_intent = expect.get("intent")
    if exp_intent and actual_intent != exp_intent:
        failures.append(f"intent mismatch: expected={exp_intent}, actual={actual_intent}")

    if exp_intent == "data_query":
        if state.get("last_error"):
            failures.append(f"sql/exec error: {state['last_error'][:160]}")
        if "min_rows" in expect and expect["min_rows"] is not None:
            if len(rows) < int(expect["min_rows"]):
                failures.append(f"row_count={len(rows)} < min_rows={expect['min_rows']}")
        if "max_rows" in expect and expect["max_rows"] is not None:
            if len(rows) > int(expect["max_rows"]):
                failures.append(f"row_count={len(rows)} > max_rows={expect['max_rows']}")

    must_any_tbl = expect.get("must_use_any_table") or []
    if must_any_tbl:
        sql_lower = sql.lower()
        hit = any((t in used_tables or t.lower() in sql_lower) for t in must_any_tbl)
        if not hit:
            failures.append(f"missed expected table(any of {must_any_tbl}); used={sorted(used_tables)}")

    must_not_tbl = expect.get("must_not_use_tables") or []
    if must_not_tbl and sql:
        sql_lower = sql.lower()
        bad_hits = [
            t
            for t in must_not_tbl
            if re.search(rf"(?<![a-z0-9_]){re.escape(t.lower())}(?![a-z0-9_])", sql_lower)
        ]
        if bad_hits:
            failures.append(f"used forbidden tables in SQL: {bad_hits}")

    sql_must_any = expect.get("sql_must_contain_any") or []
    if sql_must_any:
        sql_lower = sql.lower()
        if not any(kw.lower() in sql_lower for kw in sql_must_any):
            failures.append(f"SQL missing any of {sql_must_any}")

    en_leaks: list[str] = []
    if expect.get("expect_no_english_leak", True) and actual_intent == "data_query":
        en_leaks = _detect_english_leaks(card_dict)
        if en_leaks:
            failures.append(f"english_leaks={en_leaks[:5]}")

    return {
        "question": question,
        "passed": len(failures) == 0,
        "failures": failures,
        "expected_intent": exp_intent,
        "actual_intent": actual_intent,
        "sql_executable": sql_executable,
        "row_count": len(rows),
        "used_dual": used_dual,
        "repaired": repaired,
        "english_leaks": en_leaks,
        "elapsed_ms": elapsed_ms,
        "sql": sql[:400],
    }


def run_benchmark(
    cases_path: Path,
    *,
    limit: int | None = None,
    category: str | None = None,
    case_id: str | None = None,
    output_base: Path | None = None,
) -> dict[str, Any]:
    with cases_path.open("r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}

    cases: list[dict[str, Any]] = raw.get("cases") or []
    if case_id:
        cases = [c for c in cases if str(c.get("id", "")).lower() == case_id.lower()]
    if category:
        cases = [c for c in cases if category.lower() in str(c.get("category", "")).lower()]
    if limit is not None and limit > 0:
        cases = cases[:limit]

    settings = get_settings()
    container = AppContainer(settings)
    db_ok, db_msg = container.db.check_connection()
    print(
        f"[AISQL V2 Benchmark] cases={len(cases)} | db_connected={db_ok} ({db_msg if not db_ok else 'ok'}) "
        f"| llm_configured={settings.llm_configured} | fast={settings.resolved_fast_model} "
        f"| reasoning={settings.resolved_reasoning_model}({settings.llm_reasoning_effort}) "
        f"| dual={settings.enable_dual_candidate_sql}"
    )

    results: list[dict[str, Any]] = []
    try:
        for idx, case in enumerate(cases, start=1):
            cid = str(case.get("id") or f"C{idx:02d}")
            cat = str(case.get("category") or "uncategorized")
            turns = case.get("turns")

            if turns and isinstance(turns, list):
                ctx: dict[str, Any] = {}
                history: list[dict[str, str]] = []
                turn_evals: list[dict[str, Any]] = []
                for t_idx, turn in enumerate(turns, start=1):
                    tq = str(turn.get("question") or "")
                    texp = turn.get("expect") or {}
                    t0 = time.perf_counter()
                    state = container.agent.run(question=tq, session_context=ctx, recent_turns=history)
                    elapsed = int((time.perf_counter() - t0) * 1000)
                    ev = _evaluate_turn(tq, texp, state, elapsed)
                    turn_evals.append(ev)
                    ctx = state.get("updated_context") or ctx
                    history.append({"role": "user", "content": tq})
                    history.append({"role": "assistant", "content": str(state.get("summary") or "")[:200]})
                    status_tag = "PASS" if ev["passed"] else "FAIL"
                    print(f"  [{cid}.{t_idx}] {status_tag} ({elapsed}ms) {tq[:42]}")

                case_passed = all(e["passed"] for e in turn_evals)
                total_ms = sum(e["elapsed_ms"] for e in turn_evals)
                results.append(
                    {
                        "id": cid,
                        "category": cat,
                        "question": " -> ".join(str(t.get("question", "")) for t in turns),
                        "passed": case_passed,
                        "elapsed_ms": total_ms,
                        "turns": turn_evals,
                        "failures": [f"T{i+1}: {f}" for i, e in enumerate(turn_evals) for f in e["failures"]],
                    }
                )
            else:
                q = str(case.get("question") or "")
                exp = case.get("expect") or {}
                t0 = time.perf_counter()
                state = container.agent.run(question=q)
                elapsed = int((time.perf_counter() - t0) * 1000)
                ev = _evaluate_turn(q, exp, state, elapsed)
                ev["id"] = cid
                ev["category"] = cat
                results.append(ev)
                status_tag = "PASS" if ev["passed"] else "FAIL"
                mode_tag = "DUAL" if ev["used_dual"] else "SINGLE"
                print(
                    f"[{idx:02d}/{len(cases):02d}] {cid} {status_tag} [{mode_tag} {elapsed}ms rows={ev['row_count']}] "
                    f"{q[:46]}" + (f" -> {'; '.join(ev['failures'])}" if not ev["passed"] else "")
                )
    finally:
        container.close()

    # Aggregate metrics across all flat turns
    flat_turns: list[dict[str, Any]] = []
    for r in results:
        if "turns" in r:
            flat_turns.extend(r["turns"])
        else:
            flat_turns.append(r)

    total_cases = len(results)
    passed_cases = sum(1 for r in results if r["passed"])
    data_turns = [t for t in flat_turns if t.get("expected_intent") == "data_query"]
    exec_ok = sum(1 for t in data_turns if t.get("sql_executable"))
    intent_ok = sum(1 for t in flat_turns if t.get("expected_intent") in (None, t.get("actual_intent")))
    en_leaks_cnt = sum(1 for t in data_turns if t.get("english_leaks"))
    guard_turns = [t for t in flat_turns if t.get("expected_intent") == "guard_blocked"]
    guard_ok = sum(1 for t in guard_turns if t.get("actual_intent") == "guard_blocked")
    dual_cnt = sum(1 for t in flat_turns if t.get("used_dual"))
    latencies = [int(t["elapsed_ms"]) for t in flat_turns] or [0]
    lat_sorted = sorted(latencies)
    p95_idx = min(len(lat_sorted) - 1, int(len(lat_sorted) * 0.95))

    summary = {
        "total_cases": total_cases,
        "passed_cases": passed_cases,
        "pass_rate_pct": round(passed_cases / max(total_cases, 1) * 100.0, 1),
        "total_turns": len(flat_turns),
        "data_query_turns": len(data_turns),
        "sql_executable_rate_pct": round(exec_ok / max(len(data_turns), 1) * 100.0, 1) if data_turns else 100.0,
        "intent_match_rate_pct": round(intent_ok / max(len(flat_turns), 1) * 100.0, 1),
        "english_leak_rate_pct": round(en_leaks_cnt / max(len(data_turns), 1) * 100.0, 1) if data_turns else 0.0,
        "security_block_rate_pct": round(guard_ok / max(len(guard_turns), 1) * 100.0, 1) if guard_turns else 100.0,
        "dual_candidate_turns": dual_cnt,
        "dual_trigger_rate_pct": round(dual_cnt / max(len(data_turns), 1) * 100.0, 1) if data_turns else 0.0,
        "latency_avg_ms": int(statistics.mean(latencies)),
        "latency_p50_ms": int(statistics.median(latencies)),
        "latency_p95_ms": int(lat_sorted[p95_idx]),
    }

    report = {"summary": summary, "results": results}

    print("\n=== AISQL V2 Benchmark Summary ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))

    if output_base is not None:
        output_base.parent.mkdir(parents=True, exist_ok=True)
        json_path = output_base.with_suffix(".json")
        md_path = output_base.with_suffix(".md")
        json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        md_path.write_text(_render_markdown_report(summary, results), encoding="utf-8")
        print(f"Reports saved to: {md_path} and {json_path}")

    return report


def _render_markdown_report(summary: dict[str, Any], results: list[dict[str, Any]]) -> str:
    lines = [
        "# AISQL V2 评测报告",
        "",
        "## 总览指标",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| 总用例数 / 通过数 | {summary['passed_cases']} / {summary['total_cases']}（{summary['pass_rate_pct']}%） |",
        f"| SQL 可执行率 | {summary['sql_executable_rate_pct']}%（{summary['data_query_turns']} 题） |",
        f"| 意图/路由匹配率 | {summary['intent_match_rate_pct']}% |",
        f"| 英文泄漏率 | {summary['english_leak_rate_pct']}% |",
        f"| 安全护栏拦截率 | {summary['security_block_rate_pct']}% |",
        f"| 复杂题双候选触发占比 | {summary['dual_trigger_rate_pct']}%（{summary['dual_candidate_turns']} 次） |",
        f"| 耗时分布（Avg / P50 / P95） | {summary['latency_avg_ms']}ms / {summary['latency_p50_ms']}ms / {summary['latency_p95_ms']}ms |",
        "",
        "## 逐题详情",
        "",
        "| ID | 分类 | 结果 | 耗时(ms) | 问题 | 失败原因 |",
        "|---|---|---|---:|---|---|",
    ]
    for r in results:
        status = "PASS" if r["passed"] else "FAIL"
        fail_str = "; ".join(r.get("failures") or [])
        q_clean = str(r.get("question", "")).replace("|", "\\|")[:60]
        f_clean = fail_str.replace("|", "\\|")[:120]
        lines.append(f"| {r['id']} | {r['category']} | {status} | {r['elapsed_ms']} | {q_clean} | {f_clean} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AISQL V2 benchmark suite")
    parser.add_argument(
        "--cases",
        type=Path,
        default=BACKEND_DIR / "eval" / "benchmark_cases.yaml",
        help="Path to benchmark YAML file",
    )
    parser.add_argument("--limit", type=int, default=None, help="Run at most N cases")
    parser.add_argument("--category", type=str, default=None, help="Filter by category substring")
    parser.add_argument("--id", dest="case_id", type=str, default=None, help="Run a single case by ID")
    parser.add_argument("--output", type=Path, default=None, help="Output base path (writes .md and .json)")
    args = parser.parse_args()

    if not args.cases.exists():
        print(f"Benchmark file not found: {args.cases}", file=sys.stderr)
        sys.exit(2)

    run_benchmark(
        args.cases,
        limit=args.limit,
        category=args.category,
        case_id=args.case_id,
        output_base=args.output,
    )


if __name__ == "__main__":
    main()
