"""V2 AI Business Report Synthesizer (Python-verified stats + fast LLM insights + smart chart selection)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from app.llm.client import LLMRouterClient
from app.schemas import ResultCardPayload

ChartPref = Literal["horizontal_bar", "bar", "grouped_bar", "line", "pie", "donut", "none"]

_TECH_TOKEN_RE = re.compile(
    r"\b(?:t_sj[a-z0-9_]*|t_sfdn_[a-z0-9_]+|t_sys_[a-z0-9_]+|correction_[a-z0-9_]+|"
    r"SELECT|FROM|WHERE|LEFT JOIN|INNER JOIN|GROUP BY|ORDER BY|is_del|id_delete|isDel|JSON_EXTRACT)\b",
    re.IGNORECASE,
)

_SYNTH_SYSTEM_PROMPT = """你是广州社区矫正业务数据分析师。请根据【用户问题】、【Python 精确预计算统计】和【真实查询结果样本】，合成一份专业、简洁、零幻觉的中文业务分析报告 JSON。

### 严格纪律
1. **绝不编造数字**：所有数字必须严格取自提供的【Python 精确预计算统计】或【真实查询结果样本】；如果返回 0 行，必须如实说明当前条件下无匹配记录。
2. **100% 纯业务中文**：`title`、`scope_note`、`summary`、`kpi_highlights` 与 `suggestions` 严禁出现任何数据库物理表名（如 `t_sj_*`）、英文字段名（如 `cnt`/`org_area`）、英文枚举或 SQL 关键字！
3. **摘要要有洞察力**：`summary` 写 2~4 句自然流畅的中文业务分析（点出总量/头部/尾部/占比或异常亮点），不要干巴巴只写“共返回 N 条”。
4. **核心指标卡片克制提炼**：`kpi_highlights` 仅当存在明确业务汇总数值时提炼 0~4 项（每项含 `label`、`value`、`unit`、`tone`），明细列表且无明显汇总时可为空数组 `[]`。
5. **智能选图（`chart_preference`）**：
   - `horizontal_bar`：类别名较长（如司法所全称、中文罪名）或排名前 N；
   - `grouped_bar`：存在 2 个分类维度 + 1 个数值指标（如区县 × 管理级别 × 人数）；
   - `line`：按月/按日/按年时间序列趋势（必须 >= 2 个时间点）；
   - `donut` 或 `pie`：2~6 个互斥分类占比分布；
   - `bar`：常规分类对比或单行多指标对比；
   - `none`：纯人员明细清单、单条记录且无多指标对比、或 0 行结果，不要强行画图！
6. **个性化追问（`suggestions`）**：紧扣本次查询发现，给出 3 条具体可继续深挖的中文追问。

### 严格输出 JSON 结构
{
  "title": "简洁精准的中文报告标题（<=28字）",
  "scope_note": "1~2句纯业务中文统计口径说明（零表名、零SQL）",
  "summary": "2~4句有洞察力的中文业务分析结论",
  "kpi_highlights": [
    {"label": "指标名", "value": "格式化数值", "unit": "单位", "tone": "default|warning|danger"}
  ],
  "chart_preference": "horizontal_bar | bar | grouped_bar | line | pie | donut | none",
  "suggestions": ["追问1", "追问2", "追问3"]
}"""


def _is_id_column(col_name: str) -> bool:
    low = col_name.strip().lower()
    return (
        low in ("id", "code", "no", "sqjzrybh", "bh", "编号", "人员编号", "矫正编号", "社区矫正人员编号")
        or low.endswith("_id")
        or low.endswith("_code")
        or low.endswith("_no")
        or low.endswith("_bh")
        or low.endswith("编号")
        or low.endswith("证号")
        or low.endswith("证件号")
        or "身份证" in low
        or "手机号" in low
    )


def compute_numeric_stats(
    columns: list[str],
    rows: list[dict[str, Any]],
    col_labels: dict[str, str],
) -> dict[str, Any]:
    """Compute exact Python aggregates over all returned rows to prevent LLM math hallucination."""
    stats: dict[str, Any] = {"row_count": len(rows), "numeric_columns": {}}
    if not rows:
        return stats

    for col in columns:
        vals = [
            float(r[col])
            for r in rows
            if isinstance(r.get(col), (int, float)) and not isinstance(r.get(col), bool)
        ]
        if not vals or _is_id_column(col) or _is_id_column(col_labels.get(col, "")):
            continue
        total = sum(vals)
        stats["numeric_columns"][col_labels.get(col, col)] = {
            "sum": int(total) if total.is_integer() else round(total, 2),
            "max": int(max(vals)) if max(vals).is_integer() else round(max(vals), 2),
            "min": int(min(vals)) if min(vals).is_integer() else round(min(vals), 2),
            "avg": round(total / len(vals), 2),
        }
    return stats


def _sanitize_business_text(text: str, fallback: str) -> str:
    clean = (text or "").strip()
    if not clean:
        return fallback
    if _TECH_TOKEN_RE.search(clean):
        return fallback
    return clean


@dataclass
class SynthesisOutput:
    title: str
    scope_note: str
    summary: str
    kpi_highlights: list[dict[str, Any]] = field(default_factory=list)
    chart_preference: ChartPref = "bar"
    suggestions: list[str] = field(default_factory=list)
    used_llm: bool = False
    latency_ms: int = 0


def build_smart_echarts_block(
    columns: list[str],
    rows: list[dict[str, Any]],
    col_labels: dict[str, str],
    chart_preference: ChartPref | None = None,
    title: str = "统计可视化图表",
) -> dict[str, Any] | None:
    """Build EChartsBlockData respecting chart_preference and strict data-shape guardrails."""
    if not rows or len(columns) < 2 or chart_preference == "none":
        return None

    # Identify categorical vs numeric metric columns (strictly exclude ID/code columns from chart axes & legends!)
    cat_cols: list[str] = []
    id_cat_cols: list[str] = []
    numeric_candidates: list[str] = []
    for col in columns:
        sample = next((r.get(col) for r in rows if r.get(col) is not None), None)
        if sample is None:
            continue
        is_id = _is_id_column(col) or _is_id_column(col_labels.get(col, ""))
        if isinstance(sample, (int, float)) and not isinstance(sample, bool):
            numeric_candidates.append(col)
        else:
            if is_id:
                id_cat_cols.append(col)
            else:
                cat_cols.append(col)

    non_id_metrics = [
        c for c in numeric_candidates
        if not _is_id_column(c) and not _is_id_column(col_labels.get(c, ""))
    ]

    # Single-row result: never draw a 1-point line chart; compare >=2 metric columns as bar
    if len(rows) < 2:
        metric_cols = non_id_metrics or numeric_candidates
        if len(metric_cols) >= 2:
            row0 = rows[0]
            return {
                "type": "echarts",
                "title": title,
                "chart_type": "horizontal_bar" if chart_preference == "horizontal_bar" else "bar",
                "x_field": "指标",
                "y_field": "数值",
                "series": [
                    {
                        "name": "统计数值",
                        "data": [{"name": col_labels.get(c, c), "value": row0[c]} for c in metric_cols[:12]],
                    }
                ],
            }
        return None

    if not cat_cols or not non_id_metrics:
        return None

    # Person/record-level detail listing guardrail: when an ID/code column is present (e.g. 矫正编号) and
    # the remaining categorical column has repeated values across rows (e.g. multiple people in 天河区),
    # skip chart to avoid confusing duplicate X-axis bars or leaking ASCII codes into chart legends.
    if id_cat_cols:
        first_dim_vals = [str(r.get(cat_cols[0]) or "") for r in rows]
        if len(set(first_dim_vals)) < len(first_dim_vals):
            return None

    # Detail listing guardrail: if there are >= 5 text columns and user didn't explicitly ask for grouped_bar, skip chart
    if len(cat_cols) >= 5 and chart_preference not in ("horizontal_bar", "bar", "line"):
        return None

    num_col = non_id_metrics[0]
    metric_label = col_labels.get(num_col, num_col)

    # Multi-dimensional grouped bar when 2 categorical dims + numeric metric (e.g. 区县 × 管理级别 × 人数)
    if len(cat_cols) >= 2 and chart_preference in (None, "grouped_bar", "bar"):
        x_col, grp_col = cat_cols[0], cat_cols[1]
        x_vals = list(dict.fromkeys(str(r.get(x_col) or "未分类") for r in rows))[:15]
        grp_vals = list(dict.fromkeys(str(r.get(grp_col) or "未分类") for r in rows))
        if 2 <= len(grp_vals) <= 8 and len(x_vals) >= 2:
            pivot: dict[tuple[str, str], float] = {}
            for r in rows:
                xk = str(r.get(x_col) or "未分类")
                gk = str(r.get(grp_col) or "未分类")
                val = r.get(num_col) or 0
                pivot[(xk, gk)] = pivot.get((xk, gk), 0) + (float(val) if isinstance(val, (int, float)) else 0)
            series_list = []
            for gk in grp_vals:
                data_points = []
                for xk in x_vals:
                    v = pivot.get((xk, gk), 0)
                    num_v = int(v) if float(v).is_integer() else round(float(v), 2)
                    data_points.append({"name": xk, "value": num_v})
                series_list.append({"name": gk, "data": data_points})
            return {
                "type": "echarts",
                "title": title,
                "chart_type": "grouped_bar",
                "x_field": col_labels.get(x_col, x_col),
                "y_field": metric_label,
                "series": series_list,
            }

    # Multi-metric comparison across categories (e.g. 区县 × 在矫人数 × 走访次数 × 心理份数)
    if len(non_id_metrics) >= 2 and len(cat_cols) == 1 and len(rows) <= 15:
        x_col = cat_cols[0]
        sample_label = str(rows[0].get(x_col, ""))
        is_time = bool(re.match(r"^\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?$", sample_label))
        chosen = "line" if (is_time or chart_preference == "line") else "grouped_bar"
        series_list = [
            {
                "name": col_labels.get(mc, mc),
                "data": [{"name": str(r.get(x_col) or "未分类"), "value": r.get(mc) or 0} for r in rows[:15]],
            }
            for mc in non_id_metrics[:5]
        ]
        return {
            "type": "echarts",
            "title": title,
            "chart_type": chosen,
            "x_field": col_labels.get(x_col, x_col),
            "y_field": "数值",
            "series": series_list,
        }

    # Single-series chart selection
    label_col = cat_cols[0]
    labels_list = [str(r.get(label_col) or "未分类") for r in rows[:20]]
    max_label_len = max((len(lb) for lb in labels_list), default=0)
    is_time = bool(re.match(r"^\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?$", labels_list[0]))

    if chart_preference in ("horizontal_bar", "bar", "line", "pie", "donut"):
        chart_type: str = chart_preference
        # Guardrails: don't render pie/donut for > 8 categories, or line for non-ordered single point
        if chart_type in ("pie", "donut") and len(labels_list) > 8:
            chart_type = "horizontal_bar" if max_label_len >= 6 else "bar"
    else:
        if is_time:
            chart_type = "line"
        elif max_label_len >= 6 and len(labels_list) >= 3:
            chart_type = "horizontal_bar"
        elif len(labels_list) <= 6:
            chart_type = "donut"
        else:
            chart_type = "bar"

    series_data = [
        {"name": str(r.get(label_col) or "未分类"), "value": r.get(num_col) or 0}
        for r in rows[:20]
    ]
    return {
        "type": "echarts",
        "title": title,
        "chart_type": chart_type,
        "x_field": col_labels.get(label_col, label_col),
        "y_field": metric_label,
        "series": [{"name": metric_label, "data": series_data}],
    }


def _fmt_num(val: int | float) -> str:
    if isinstance(val, int) or (isinstance(val, float) and val.is_integer()):
        return f"{int(val):,}"
    return f"{round(float(val), 2):,}"


def _is_non_additive_label(label: str) -> bool:
    return any(tok in label for tok in ("平均", "均值", "率", "占比", "比例", "最高", "最低", "时长", "年龄"))


def _infer_chart_preference(
    columns: list[str],
    rows: list[dict[str, Any]],
    col_labels: dict[str, str],
) -> ChartPref:
    if not rows or len(columns) < 2:
        return "none"
    preview = build_smart_echarts_block(columns, rows, col_labels, chart_preference=None)
    if preview is None:
        return "none"
    ct = str(preview.get("chart_type") or "bar")
    if ct in ("horizontal_bar", "bar", "grouped_bar", "line", "pie", "donut"):
        return ct  # type: ignore[return-value]
    return "bar"


def _build_insight_summary(
    *,
    columns: list[str],
    rows: list[dict[str, Any]],
    col_labels: dict[str, str],
    stats: dict[str, Any],
    default_summary: str,
) -> str:
    """0ms zero-hallucination deterministic business insight generator grounded 100% in SQL rows."""
    if not rows:
        return "按当前筛选条件共查询到 0 条匹配记录；当前业务范围或时间区间内暂无符合条件的数据。"

    dim_cols: list[str] = []
    metric_cols: list[str] = []
    for c in columns:
        sample = next((r.get(c) for r in rows if r.get(c) is not None), None)
        if sample is None:
            continue
        is_id = _is_id_column(c) or _is_id_column(col_labels.get(c, ""))
        if isinstance(sample, (int, float)) and not isinstance(sample, bool):
            if not is_id:
                metric_cols.append(c)
        elif not is_id:
            dim_cols.append(c)

    if len(rows) == 1:
        r0 = rows[0]
        parts = [f"{col_labels.get(c, c)}为 {r0.get(c)}" for c in columns if r0.get(c) not in (None, "")]
        if parts:
            return f"实时查询共返回 1 条结果：{'，'.join(parts[:6])}。"
        return default_summary

    num_stats: dict[str, dict[str, Any]] = stats.get("numeric_columns") or {}
    if not dim_cols or not metric_cols:
        return default_summary

    x_col = dim_cols[0]
    m_col = metric_cols[0]
    m_lbl = col_labels.get(m_col, m_col)
    m_info = num_stats.get(m_lbl) or {}
    x_vals = [str(r.get(x_col) or "未分类") for r in rows]
    is_time = bool(re.match(r"^\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?$", x_vals[0]))

    # Extract numeric pairs cleanly
    pairs: list[tuple[str, float]] = []
    for r in rows:
        v = r.get(m_col)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            pairs.append((str(r.get(x_col) or "未分类"), float(v)))

    if not pairs:
        return default_summary

    # 1. Time-series trend insight
    if is_time and len(pairs) >= 2:
        ordered = sorted(pairs, key=lambda item: item[0])
        first_t, first_v = ordered[0]
        last_t, last_v = ordered[-1]
        peak_t, peak_v = max(ordered, key=lambda item: item[1])
        delta = last_v - first_v
        if delta > 0:
            trend_desc = f"较期初增加 {_fmt_num(delta)}"
        elif delta < 0:
            trend_desc = f"较期初减少 {_fmt_num(abs(delta))}"
        else:
            trend_desc = "与期初持平"
        sent1 = f"共统计 {first_t} 至 {last_t} 共 {len(ordered)} 个周期，最新周期（{last_t}）{m_lbl}为 {_fmt_num(last_v)}（{trend_desc}）。"
        sent2 = f"期间峰值出现在 {peak_t}（{_fmt_num(peak_v)}）"
        if m_info and not _is_non_additive_label(m_lbl):
            sent2 += f"，累计{m_lbl}合计 {_fmt_num(m_info['sum'])}、均值 {_fmt_num(m_info['avg'])}。"
        else:
            sent2 += f"，均值 {_fmt_num(m_info.get('avg', last_v))}。"
        return sent1 + sent2

    # 2. Categorical ranking / distribution insight
    sorted_pairs = sorted(pairs, key=lambda item: item[1], reverse=True)
    top_name, top_val = sorted_pairs[0]
    additive = not _is_non_additive_label(m_lbl)
    total_val = float(m_info.get("sum", sum(v for _, v in pairs)))

    if additive and total_val > 0:
        top_pct = round(top_val / total_val * 100.0, 1)
        sent1 = f"共统计 {len(rows)} 项结果，{m_lbl}合计 {_fmt_num(total_val)}；其中「{top_name}」最高，为 {_fmt_num(top_val)}（占比 {top_pct}%）。"
    else:
        sent1 = f"共统计 {len(rows)} 项结果，其中「{top_name}」的{m_lbl}最高，为 {_fmt_num(top_val)}。"

    extra_parts: list[str] = []
    if len(sorted_pairs) >= 2:
        sec_name, sec_val = sorted_pairs[1]
        if sec_name != top_name:
            extra_parts.append(f"其次为「{sec_name}」（{_fmt_num(sec_val)}）")
    if len(sorted_pairs) >= 3:
        low_name, low_val = sorted_pairs[-1]
        if low_name not in (top_name, sorted_pairs[1][0]):
            extra_parts.append(f"最低为「{low_name}」（{_fmt_num(low_val)}）")
    if len(metric_cols) >= 2:
        m2_col = metric_cols[1]
        m2_lbl = col_labels.get(m2_col, m2_col)
        m2_info = num_stats.get(m2_lbl)
        if m2_info:
            if not _is_non_additive_label(m2_lbl):
                extra_parts.append(f"同时{m2_lbl}合计 {_fmt_num(m2_info['sum'])}")
            else:
                extra_parts.append(f"同时{m2_lbl}均值为 {_fmt_num(m2_info['avg'])}")

    if extra_parts:
        return sent1 + "，".join(extra_parts) + "。"
    return sent1


class ReportSynthesizer:
    """V2.2 0ms zero-hallucination business report synthesizer (merges SQL <meta> + Python stats; optional LLM mode)."""

    def __init__(self, llm: LLMRouterClient | None) -> None:
        self.llm = llm

    def synthesize(
        self,
        *,
        question: str,
        rewritten_question: str,
        columns: list[str],
        rows: list[dict[str, Any]],
        col_labels: dict[str, str],
        scope_meta: list[str],
        default_summary: str,
        max_limit: int = 1000,
        fast_meta: dict[str, Any] | None = None,
        use_llm: bool = False,
    ) -> SynthesisOutput:
        stats = compute_numeric_stats(columns, rows, col_labels)
        fallback_scope = f"基于广州市社区矫正只读业务数据实时统计生成（单次最多展示 {max_limit} 条记录）。"
        fallback_title = question.strip()[:28] or "数据统计分析报告"

        # V2.2 default: 0ms zero-hallucination deterministic synthesis using SQL-embedded <meta> + exact Python stats!
        # Eliminates the 3.7~4.3s serial LLM roundtrip while keeping 100% numeric accuracy.
        if not use_llm or len(rows) == 0 or (len(rows) == 1 and len(columns) <= 4):
            return self._deterministic_output(
                rows=rows,
                columns=columns,
                col_labels=col_labels,
                stats=stats,
                fallback_title=fallback_title,
                fallback_scope=fallback_scope,
                fallback_summary=default_summary,
                fast_meta=fast_meta,
            )

        if self.llm is not None and self.llm.settings.llm_configured:
            try:
                sample_rows = [
                    {col_labels.get(c, c): r.get(c) for c in columns}
                    for r in rows[:20]
                ]
                user_prompt = (
                    f"【用户原始问题】{question}\n"
                    f"【语义补全问题】{rewritten_question}\n"
                    f"【统计范围元信息】{' | '.join(scope_meta)}\n"
                    f"【Python 精确预计算统计】\n{json.dumps(stats, ensure_ascii=False)}\n"
                    f"【真实查询结果（前 {len(sample_rows)} / 共 {len(rows)} 行）】\n"
                    f"{json.dumps(sample_rows, ensure_ascii=False)}"
                )
                raw, latency_ms = self.llm.call_fast_json(_SYNTH_SYSTEM_PROMPT, user_prompt, max_tokens=500)
                return self._normalize_output(
                    raw=raw,
                    rows=rows,
                    fallback_title=fallback_title,
                    fallback_scope=fallback_scope,
                    fallback_summary=default_summary,
                    latency_ms=latency_ms,
                )
            except Exception:
                pass

        return self._deterministic_output(
            rows=rows,
            columns=columns,
            col_labels=col_labels,
            stats=stats,
            fallback_title=fallback_title,
            fallback_scope=fallback_scope,
            fallback_summary=default_summary,
            fast_meta=fast_meta,
        )

    @staticmethod
    def _deterministic_output(
        *,
        rows: list[dict[str, Any]],
        columns: list[str],
        col_labels: dict[str, str],
        stats: dict[str, Any],
        fallback_title: str,
        fallback_scope: str,
        fallback_summary: str,
        fast_meta: dict[str, Any] | None = None,
    ) -> SynthesisOutput:
        meta = fast_meta or {}
        title = _sanitize_business_text(str(meta.get("title") or ""), fallback_title)[:48]
        scope_note = _sanitize_business_text(str(meta.get("scope") or meta.get("scope_note") or ""), fallback_scope)
        summary = _build_insight_summary(
            columns=columns,
            rows=rows,
            col_labels=col_labels,
            stats=stats,
            default_summary=fallback_summary,
        )

        # Chart preference: honor validated <meta>.chart when rows exist, otherwise auto-infer from data shape
        valid_prefs = ("horizontal_bar", "bar", "grouped_bar", "line", "pie", "donut", "none")
        pref_raw = str(meta.get("chart") or meta.get("chart_preference") or "").strip().lower()
        if not rows:
            chart_pref: ChartPref = "none"
        elif pref_raw in valid_prefs:
            chart_pref = pref_raw  # type: ignore[assignment]
        else:
            chart_pref = _infer_chart_preference(columns, rows, col_labels)

        # Build concise KPI highlights (0~4 items) grounded strictly in Python numeric stats
        kpis: list[dict[str, Any]] = []
        if rows:
            num_stats: dict[str, dict[str, Any]] = stats.get("numeric_columns") or {}
            has_id_col = any(_is_id_column(c) or _is_id_column(col_labels.get(c, "")) for c in columns)
            if len(rows) == 1:
                for lbl, info in list(num_stats.items())[:4]:
                    kpis.append({"label": lbl[:16], "value": _fmt_num(info["sum"]), "unit": "", "tone": "default"})
            elif has_id_col and len(columns) >= 4:
                kpis = [{"label": "匹配记录", "value": f"{len(rows):,}", "unit": "条", "tone": "default"}]
            elif len(num_stats) == 1:
                lbl, info = next(iter(num_stats.items()))
                if not _is_non_additive_label(lbl):
                    kpis.append({"label": f"{lbl}合计"[:16], "value": _fmt_num(info["sum"]), "unit": "", "tone": "default"})
                kpis.append({"label": "统计项数", "value": f"{len(rows):,}", "unit": "项", "tone": "default"})
                kpis.append({"label": f"最高{lbl}"[:16], "value": _fmt_num(info["max"]), "unit": "", "tone": "default"})
                if len(rows) >= 3:
                    kpis.append({"label": f"平均{lbl}"[:16], "value": _fmt_num(info["avg"]), "unit": "", "tone": "default"})
            elif len(num_stats) >= 2:
                for lbl, info in list(num_stats.items())[:3]:
                    if not _is_non_additive_label(lbl):
                        kpis.append({"label": f"{lbl}合计"[:16], "value": _fmt_num(info["sum"]), "unit": "", "tone": "default"})
                    else:
                        kpis.append({"label": f"{lbl}均值"[:16], "value": _fmt_num(info["avg"]), "unit": "", "tone": "default"})
                kpis.append({"label": "统计项数", "value": f"{len(rows):,}", "unit": "项", "tone": "default"})

        raw_sugg = meta.get("suggestions") or []
        suggestions = [
            str(s).strip()
            for s in raw_sugg
            if str(s).strip() and not _TECH_TOKEN_RE.search(str(s))
        ][:3]
        if not suggestions:
            suggestions = ["本月在矫概况和各区在矫排名", "本月定位预警概况和各区定位明细", "本季度收解矫和执行地变更统计"]

        return SynthesisOutput(
            title=title,
            scope_note=scope_note,
            summary=summary,
            kpi_highlights=kpis[:4],
            chart_preference=chart_pref,
            suggestions=suggestions,
            used_llm=False,
            latency_ms=0,
        )

    def _normalize_output(
        self,
        *,
        raw: dict[str, Any],
        rows: list[dict[str, Any]],
        fallback_title: str,
        fallback_scope: str,
        fallback_summary: str,
        latency_ms: int,
    ) -> SynthesisOutput:
        title = _sanitize_business_text(str(raw.get("title") or ""), fallback_title)[:48]
        scope_note = _sanitize_business_text(str(raw.get("scope_note") or ""), fallback_scope)
        summary = _sanitize_business_text(str(raw.get("summary") or ""), fallback_summary)

        kpis: list[dict[str, Any]] = []
        if rows:
            for item in (raw.get("kpi_highlights") or [])[:4]:
                if not isinstance(item, dict):
                    continue
                lbl = _sanitize_business_text(str(item.get("label") or ""), "")
                val = str(item.get("value") if item.get("value") is not None else "").strip()
                if not lbl or not val:
                    continue
                tone = str(item.get("tone") or "default").strip()
                if tone not in ("default", "warning", "danger"):
                    tone = "default"
                kpis.append(
                    {
                        "label": lbl[:16],
                        "value": val[:24],
                        "unit": str(item.get("unit") or "")[:8],
                        "tone": tone,
                    }
                )

        pref_raw = str(raw.get("chart_preference") or "").strip().lower()
        valid_prefs = ("horizontal_bar", "bar", "grouped_bar", "line", "pie", "donut", "none")
        pref: ChartPref = pref_raw if pref_raw in valid_prefs else ("none" if not rows else "bar")  # type: ignore[assignment]

        suggestions = [
            str(s).strip()
            for s in (raw.get("suggestions") or [])
            if str(s).strip() and not _TECH_TOKEN_RE.search(str(s))
        ][:3]
        if not suggestions:
            suggestions = ["本月在矫概况和各区在矫排名", "本月定位预警概况和各区定位明细", "本季度收解矫和执行地变更统计"]

        return SynthesisOutput(
            title=title,
            scope_note=scope_note,
            summary=summary,
            kpi_highlights=kpis,
            chart_preference=pref,
            suggestions=suggestions,
            used_llm=True,
            latency_ms=latency_ms,
        )

    @staticmethod
    def _fallback_output(
        *,
        rows: list[dict[str, Any]],
        columns: list[str],
        col_labels: dict[str, str],
        stats: dict[str, Any],
        fallback_title: str,
        fallback_scope: str,
        fallback_summary: str,
    ) -> SynthesisOutput:
        kpis: list[dict[str, Any]] = []
        if rows:
            num_stats = stats.get("numeric_columns") or {}
            if len(rows) == 1:
                for lbl, info in list(num_stats.items())[:4]:
                    kpis.append({"label": lbl, "value": f"{info['sum']:,}", "unit": "", "tone": "default"})
            elif len(num_stats) == 1:
                lbl, info = next(iter(num_stats.items()))
                kpis = [
                    {"label": f"{lbl}合计", "value": f"{info['sum']:,}", "unit": "", "tone": "default"},
                    {"label": "统计项数", "value": f"{len(rows):,}", "unit": "项", "tone": "default"},
                    {"label": f"最高{lbl}", "value": f"{info['max']:,}", "unit": "", "tone": "default"},
                ]
        return SynthesisOutput(
            title=fallback_title,
            scope_note=fallback_scope,
            summary=fallback_summary,
            kpi_highlights=kpis,
            chart_preference="none" if not rows else "bar",
            suggestions=["本月在矫概况和各区在矫排名", "本月定位预警概况和各区定位明细", "本季度收解矫和执行地变更统计"],
            used_llm=False,
            latency_ms=0,
        )


def assemble_report_card(
    *,
    synthesis: SynthesisOutput,
    columns: list[str],
    localized_rows: list[dict[str, Any]],
    col_labels: dict[str, str],
    meta: list[str],
    notice: str | None = None,
) -> ResultCardPayload:
    """Assemble final report-level ResultCardPayload (KPI highlights + smart chart + Chinese table)."""
    blocks: list[dict[str, Any]] = []

    if synthesis.kpi_highlights:
        blocks.append(
            {
                "type": "kpi_grid",
                "title": "核心统计摘要",
                "columns": min(len(synthesis.kpi_highlights), 4),
                "items": synthesis.kpi_highlights,
            }
        )

    chart_block = build_smart_echarts_block(
        columns=columns,
        rows=localized_rows,
        col_labels=col_labels,
        chart_preference=synthesis.chart_preference,
        title="可视化统计图",
    )
    if chart_block:
        blocks.append(chart_block)

    if columns:
        blocks.append(
            {
                "type": "table",
                "title": f"查询结果明细（共 {len(localized_rows)} 条）",
                "columns": [
                    {
                        "key": c,
                        "label": col_labels.get(c, c),
                        "align": "right"
                        if isinstance(
                            next((r.get(c) for r in localized_rows if r.get(c) is not None), None),
                            (int, float),
                        )
                        else "left",
                    }
                    for c in columns
                ],
                "rows": localized_rows[:200],
            }
        )

    return ResultCardPayload(
        title=synthesis.title,
        scope_note=synthesis.scope_note,
        summary=synthesis.summary,
        meta=meta,
        data_status="live",
        notice=notice,
        blocks=blocks,
        suggestions=synthesis.suggestions,
    )
