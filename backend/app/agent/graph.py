"""Dual-engine LangGraph orchestrator: deterministic themes + open Text-to-SQL with self-repair."""

from __future__ import annotations

import re
import time
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, StateGraph
from openai import OpenAI

from app.config import Settings
from app.db.engine import DatabaseClient
from app.db.guard import GuardResult, SqlGuard, strip_sql_fences
from app.schemas import OrgContext, ResultCardPayload, TraceItem
from app.semantic.loader import SemanticCatalog
from app.semantic.retriever import SemanticRetriever
from app.semantic.themes import GZ_DISTRICTS, QueryFilters, ThemeExecutor, strip_time_expressions

StageCallback = Callable[[str, str], None]
TraceCallback = Callable[[TraceItem], None]

_SQL_XML_RE = re.compile(r"<sql>\s*(.*?)\s*</sql>", flags=re.IGNORECASE | re.DOTALL)
_REASON_XML_RE = re.compile(r"<reasoning>\s*(.*?)\s*</reasoning>", flags=re.IGNORECASE | re.DOTALL)
_TABLE_LITERAL_RE = re.compile(r"\b(?:t_sj[a-z0-9_]*|t_sfdn_[a-z0-9_]+|t_sys_[a-z0-9_]+|correction_[a-z0-9_]+)\b", re.IGNORECASE)

_CHITCHAT_PATTERNS = (
    "你好", "您好", "hello", "hi", "你是谁", "你能做什么", "怎么用", "帮助", "谢谢", "再见", "拜拜", "功能介绍",
)

# Keywords indicating fine-grained ad-hoc analytical queries that should route to Open Text-to-SQL
_ADHOC_TEXT2SQL_HINTS = (
    "月度考核", "达标率", "达标", "学习时长", "服务时长", "审批工单", "工单来源",
    "一体机请假", "外呼状态", "活体抽查", "按月趋势", "按月统计", "按月份", "按月", "按周", "按日", "按年",
    "趋势", "sql", "明细表", "明细清单", "平均", "同比", "环比", "多少条记录", "列出所有",
    "top", "前5", "前10", "前20", "最长", "最短", "最多", "最少", "时长",
    "管理级别", "各管理", "结束类型", "end_type", "不同", "分别", "对比",
    "历史上", "历年", "超过", "交叉",
)

_DOMAIN_HINTS = (
    "在矫", "解矫", "矫正", "罪名", "缓刑", "管制", "假释", "区", "司法所", "定位",
    "打卡", "缺卡", "超时", "越界", "监管", "公益", "教育", "谈话", "走访", "汇报",
    "心理", "电话", "外呼", "抽查", "请假", "外出", "执行地", "移出", "中止", "终止",
    "调查评估", "方案", "危险性", "风险", "指标", "文化程度", "年龄", "考核", "工单", "人数", "排名",
)


class AgentState(TypedDict, total=False):
    question: str
    rewritten_question: str
    session_context: dict[str, Any]
    recent_turns: list[dict[str, str]]
    org_context: OrgContext | None
    filters: QueryFilters
    updated_context: dict[str, Any]
    route: Literal["theme", "text2sql", "chitchat"]
    theme_id: str | None
    retrieved_tables: list[str]
    table_scores: dict[str, float]
    matched_terms: list[str]
    retrieval_mode: str
    m_schema: str
    examples: list[dict[str, Any]]
    sql: str
    sql_reasoning: str
    llm_skipped: bool
    guard_ok: bool
    guard_checks: list[str]
    guard_hints: list[str]
    rows: list[dict[str, Any]]
    columns: list[str]
    repair_attempts: int
    last_error: str | None
    card: ResultCardPayload
    summary: str
    traces: list[TraceItem]


def extract_xml_sql(content: str) -> tuple[str, str]:
    """Parse <reasoning> and <sql> tags from LLM output with safe fallback."""
    reasoning = ""
    m_reason = _REASON_XML_RE.search(content)
    if m_reason:
        reasoning = m_reason.group(1).strip()

    m_sql = _SQL_XML_RE.search(content)
    if m_sql:
        return strip_sql_fences(m_sql.group(1)), reasoning

    # Fallback: extract ```sql ... ``` fenced block
    m_fence = re.search(r"```(?:sql)?\s*(.*?)\s*```", content, flags=re.IGNORECASE | re.DOTALL)
    if m_fence:
        return strip_sql_fences(m_fence.group(1)), reasoning

    return strip_sql_fences(content), reasoning


# Open analytical intent regex used when LLM is configured to prevent fixed themes from hijacking freeform questions
_OPEN_ANALYSIS_RE = re.compile(
    r"按|排|前\s*\d+|最|各|每|分别|对比|趋势|占比|分布|多少|哪些|所有|全部|列表|明细|记录|"
    r"超过|小于|大于|平均|合计|历史|变化|任务|申请|不同|各自|top|sql",
    flags=re.IGNORECASE,
)

_THEME_PHRASE_TOKENS = sorted(
    [
        "收解矫与执行地变更", "危险性评估指标", "矫正类别分布", "危险性评估", "执行地变更",
        "日常监管", "定位与预警", "定位预警", "调查评估", "审前调查", "委托来源",
        "矫正方案", "帮扶方案", "方案详情", "指标分布", "三级指标", "人员画像",
        "在矫概览", "在矫概况", "在矫人数", "在矫排名", "新增在矫", "增加来源",
        "各区在矫", "在管概况", "在管人数", "在册人数", "在矫情况", "在矫统计",
        "公益活动", "社区服务", "集中教育", "电话报告", "实地走访", "个别谈话",
        "当面报告", "罪名分布", "风险等级", "评估报告", "收解矫", "迁入迁出",
        "减少原因", "人员减少", "终止矫正", "定位", "预警", "打卡", "缺卡", "越界",
        "超时", "基站", "请假", "外呼", "解矫", "移出", "缓刑", "管制", "假释", "高风险",
    ],
    key=len,
    reverse=True,
)

_FILLER_TOKENS = sorted(
    [
        "请帮我", "帮我", "请问", "查一下", "查询", "查看", "看看", "怎么样", "正常吗",
        "有没有", "当前", "现在", "一下", "情况", "如何", "什么", "全市", "广州市",
        "广州", "各区", "那", "的", "呢", "吗", "吧", "呀", "啊", "和", "与", "及", "、",
    ],
    key=len,
    reverse=True,
)


def _has_unknown_residual_entity(question: str) -> bool:
    """Detect residual unknown entities (e.g. missed person name) so citywide themes never hijack entity queries."""
    s = strip_time_expressions(question)
    for d in GZ_DISTRICTS:
        s = s.replace(d, " ").replace(d[:-1], " ")
    for tok in _THEME_PHRASE_TOKENS:
        s = s.replace(tok, " ")
    for tok in _FILLER_TOKENS:
        s = s.replace(tok, " ")
    residual = re.sub(r"[\s，,。\.？?！!：:；;（）()\[\]“”\"'·\-_/]+", "", s)
    return len(residual) >= 2


_PERSON_LOCATION_HINTS = ("定位", "打卡", "缺卡", "越界", "超时", "基站")
_PERSON_PLAN_HINTS = ("矫正方案", "帮扶方案", "方案")

_HAS_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")

_COLUMN_ALIAS_ZH: dict[str, str] = {
    "cnt": "数量",
    "count": "数量",
    "num": "数量",
    "total": "合计",
    "total_cnt": "总人数",
    "total_count": "总计",
    "person_cnt": "人数",
    "person_count": "人数",
    "active_cnt": "在矫人数",
    "in_correction_cnt": "在矫人数",
    "pass_cnt": "达标人数",
    "passed_cnt": "达标人数",
    "fail_cnt": "未达标人数",
    "unpass_cnt": "未达标人数",
    "not_pass_cnt": "未达标人数",
    "new_cnt": "新增人数",
    "reduced_cnt": "减少人数",
    "key_cnt": "重点管理人数",
    "task_cnt": "任务场次",
    "assign_cnt": "指派人次",
    "joined_cnt": "参与人次",
    "apply_cnt": "申请次数",
    "leave_cnt": "请假次数",
    "loc_cnt": "定位次数",
    "report_cnt": "报告份数",
    "alert_cnt": "预警次数",
    "check_days": "监测人天",
    "full_submit_days": "全达标人天",
    "missing_days": "缺卡人天",
    "overtime_days": "超时人天",
    "out_city_days": "市越界人天",
    "out_area_days": "区越界人天",
    "org_area": "所属区县",
    "district": "所属区县",
    "district_name": "所属区县",
    "area_name": "所属区县",
    "org_name": "司法所",
    "office_name": "司法所",
    "dept_name": "司法所",
    "dept_code": "机构编码",
    "org_code": "机构编码",
    "jzjgszsfs": "所属司法所编码",
    "sqjzrybh": "矫正人员编号",
    "manage_level": "管理级别",
    "inmates_type": "管理级别",
    "jzlb": "矫正类别",
    "jzlb_norm": "矫正类别",
    "charge": "罪名",
    "charge_name": "罪名",
    "end_type": "结束类型",
    "end_type_norm": "结束类型",
    "apply_type": "变更类型",
    "apply_type_label": "变更类型",
    "approval_status": "审批状态",
    "change_scope": "变更范围",
    "scope_norm": "变更范围",
    "leave_type": "请假类型",
    "leave_type_norm": "请假类型",
    "leave_state": "请假状态",
    "leave_status": "请假状态",
    "leave_hours": "请假时长（小时）",
    "duration_hours": "时长（小时）",
    "duration": "时长",
    "hours": "时长（小时）",
    "stat_month": "月份",
    "month": "月份",
    "stat_year": "年份",
    "year": "年份",
    "stat_date": "日期",
    "date": "日期",
    "time": "时间",
    "start_time": "开始时间",
    "end_time": "结束时间",
    "create_time": "创建时间",
    "update_time": "更新时间",
    "record_time": "记录时间",
    "outbound_date": "外呼日期",
    "check_date": "打卡日期",
    "rate": "比率",
    "pass_rate": "达标率",
    "percent": "占比",
    "pct": "占比",
    "ratio": "占比",
    "avg_study_time": "平均学习时长",
    "avg_service_time": "平均服务时长",
    "study_time": "学习时长",
    "service_time": "服务时长",
    "sum_loc_records": "定位记录总数",
    "risk_level": "风险等级",
    "risk_level_code": "风险等级",
    "tag_group_name": "标签组",
    "tag_name": "标签名称",
    "sex": "性别",
    "age": "年龄",
    "whcd": "文化程度",
    "hyzk": "婚姻状况",
    "mz": "民族",
    "real_name": "姓名",
    "status": "状态",
    "type": "类型",
    "source": "来源",
    "order_type": "审批类型",
    "id": "记录编号",
    "leave_record_id": "请假记录编号",
    "prisoner_id": "对象编号",
    "prisonerinfo_id": "对象编号",
    "metric": "指标",
    "value": "数值",
    "label": "分类项",
}

_ENUM_VALUE_ZH: dict[str, str] = {
    "NORMAL_EXPIRE": "正常期满解矫",
    "TRANSFER": "执行地变更移出",
    "TERMINATE": "终止矫正",
    "SUSPEND": "中止矫正",
    "APPROVED": "已审批通过",
    "WITHDRAWN": "已撤回",
    "SOCIAL_PENDING": "社矫待审批",
    "SOCIAL_REJECTED": "社矫已驳回",
    "RECEIVE_PENDING": "接收方待审批",
    "RECEIVE_REJECTED": "接收方已驳回",
    "CITY_IN": "市内跨区变更",
    "PROVINCE_OUT": "跨省变更",
    "CITY_OUT": "跨市变更",
    "CITY_IN_DISTRICT": "区内转所",
    "FINISH": "已办结",
    "APPROVE": "审批中",
    "PASS": "达标",
    "FAIL": "未达标",
    "UNKNOWN": "未分类",
    "NULL": "未填写",
    "NONE": "未填写",
}


def localize_cell_value(val: Any, is_numeric_col: bool = False) -> Any:
    """Translate English enum codes and null strings to clean Chinese labels while preserving numbers."""
    if val is None:
        return 0 if is_numeric_col else "未填写"
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return val
    if isinstance(val, bool):
        return "是" if val else "否"
    s = str(val).strip()
    if not s:
        return "未填写"
    mapped = _ENUM_VALUE_ZH.get(s.upper())
    if mapped is not None:
        return mapped
    return s


def localize_column_label(
    col_name: str,
    catalog: SemanticCatalog | None = None,
    is_numeric: bool = False,
) -> str:
    """Guarantee a clean Chinese display label for any SQL result column."""
    raw = str(col_name or "").strip()
    if not raw:
        return "统计指标" if is_numeric else "分类项"

    # 1. Already contains Chinese -> polish separator patterns (e.g. 时长_小时 -> 时长（小时）)
    if _HAS_CHINESE_RE.search(raw):
        cleaned = re.sub(r"_小时$", "（小时）", raw)
        cleaned = re.sub(r"_分钟$", "（分钟）", cleaned)
        cleaned = re.sub(r"_百分比$", "（%）", cleaned)
        cleaned = re.sub(r"_元$", "（元）", cleaned)
        cleaned = re.sub(r"_(?:cnt|count|num|name|label)$", "", cleaned, flags=re.IGNORECASE)
        return cleaned.replace("_", " ").strip() or ("统计指标" if is_numeric else "分类项")

    low = raw.lower()
    # 2. Direct alias table lookup
    if low in _COLUMN_ALIAS_ZH:
        return _COLUMN_ALIAS_ZH[low]

    # 3. SemanticCatalog 40-table column comment lookup
    if catalog is not None:
        for tbl in catalog.tables:
            for col in tbl.get("core_columns", []):
                if str(col.get("name", "")).lower() == low:
                    comment = str(col.get("comment", "")).strip()
                    if comment and _HAS_CHINESE_RE.search(comment):
                        # Strip parenthetical/colon details to keep table header concise
                        short = re.split(r"[（(:：，,；;]", comment)[0].strip()
                        if short and _HAS_CHINESE_RE.search(short):
                            return short[:14]

    # 4. Stem/keyword fallback
    if any(tok in low for tok in ("rate", "pct", "percent", "ratio")):
        return "占比"
    if any(tok in low for tok in ("hour", "duration")):
        return "时长（小时）"
    if any(tok in low for tok in ("avg", "mean")):
        return "平均值"
    if any(tok in low for tok in ("sum", "total")):
        return "合计"
    if any(tok in low for tok in ("cnt", "count", "num", "qty")):
        return "数量"
    if "month" in low:
        return "月份"
    if "year" in low:
        return "年份"
    if "date" in low:
        return "日期"
    if "time" in low:
        return "时间"
    if "district" in low or "area" in low:
        return "所属区县"
    if "office" in low or "dept" in low or "org" in low:
        return "所属机构"
    if "type" in low:
        return "类型"
    if "status" in low or "state" in low:
        return "状态"
    if "name" in low or "label" in low:
        return "名称"
    if low == "id" or low.endswith("_id"):
        return "编号"

    return "统计指标" if is_numeric else "分类项"


def localize_query_result(
    columns: list[str],
    rows: list[dict[str, Any]],
    catalog: SemanticCatalog | None = None,
) -> tuple[list[str], list[dict[str, Any]], dict[str, str]]:
    """Return localized Chinese column labels, localized row dicts (keyed by original col), and col->label map."""
    numeric_flags: dict[str, bool] = {}
    for col in columns:
        sample = next((r.get(col) for r in rows if r.get(col) is not None), None)
        numeric_flags[col] = isinstance(sample, (int, float)) and not isinstance(sample, bool)

    col_to_label: dict[str, str] = {}
    used_labels: dict[str, int] = {}
    for col in columns:
        base_label = localize_column_label(col, catalog=catalog, is_numeric=numeric_flags[col])
        cnt = used_labels.get(base_label, 0) + 1
        used_labels[base_label] = cnt
        final_label = base_label if cnt == 1 else f"{base_label}{cnt}"
        col_to_label[col] = final_label

    localized_rows: list[dict[str, Any]] = []
    for r in rows:
        localized_rows.append(
            {col: localize_cell_value(r.get(col), is_numeric_col=numeric_flags[col]) for col in columns}
        )

    return [col_to_label[c] for c in columns], localized_rows, col_to_label


def _is_id_column(col_name: str) -> bool:
    low = col_name.strip().lower()
    return (
        low in ("id", "code", "no", "sqjzrybh")
        or low.endswith("_id")
        or low.endswith("_code")
        or low.endswith("_no")
        or low.endswith("编号")
    )


def recommend_echarts_block(
    columns: list[str],
    rows: list[dict[str, Any]],
    title: str,
    col_labels: dict[str, str] | None = None,
) -> dict[str, Any] | None:
    """Auto-recommend bar/line/pie/grouped-bar chart with 100% Chinese labels; never emit a 1-point line chart."""
    if not rows or len(columns) < 2:
        return None

    labels = col_labels or {c: localize_column_label(c) for c in columns}

    # Single-row result: never draw a 1-point line chart; compare multiple numeric metric columns as bar chart
    if len(rows) < 2:
        row0 = rows[0]
        numeric_cols = [
            col
            for col in columns
            if isinstance(row0.get(col), (int, float)) and not isinstance(row0.get(col), bool)
        ]
        metric_cols = [c for c in numeric_cols if not _is_id_column(c)] or numeric_cols
        if len(metric_cols) >= 2:
            return {
                "type": "echarts",
                "title": title,
                "chart_type": "bar",
                "x_field": "指标",
                "y_field": "数值",
                "series": [
                    {
                        "name": "统计数值",
                        "data": [{"name": labels.get(col, col), "value": row0[col]} for col in metric_cols[:12]],
                    }
                ],
            }
        return None

    # Multi-row result: separate categorical/date columns and numeric metric columns (skip ID/code cols first)
    cat_cols: list[str] = []
    numeric_candidates: list[str] = []
    for col in columns:
        sample = next((r[col] for r in rows if r.get(col) is not None), None)
        if sample is None:
            continue
        if isinstance(sample, (int, float)) and not isinstance(sample, bool):
            numeric_candidates.append(col)
        else:
            cat_cols.append(col)

    if not cat_cols or not numeric_candidates:
        return None

    non_id_metrics = [c for c in numeric_candidates if not _is_id_column(c)]
    num_col = non_id_metrics[0] if non_id_metrics else numeric_candidates[0]
    metric_label = labels.get(num_col, num_col)

    # Multi-dimensional grouped bar chart when 2 categorical columns + numeric metric (e.g. 区县 × 管理级别 × 人数)
    if len(cat_cols) >= 2:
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
                "chart_type": "bar",
                "x_field": labels.get(x_col, x_col),
                "y_field": metric_label,
                "series": series_list,
            }

    label_col = cat_cols[0]
    sample_label = str(rows[0].get(label_col, ""))
    is_time = bool(re.match(r"^\d{4}[-/]\d{1,2}(?:[-/]\d{1,2})?$", sample_label))
    if is_time:
        chart_type = "line"
    elif len(rows) <= 6:
        chart_type = "pie"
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
        "x_field": labels.get(label_col, label_col),
        "y_field": metric_label,
        "series": [{"name": metric_label, "data": series_data}],
    }


def build_text2sql_summary(
    columns: list[str],
    rows: list[dict[str, Any]],
    col_labels: dict[str, str],
) -> str:
    """Build a concise, informative Chinese natural-language summary grounded in real query results."""
    if not rows:
        return "已完成实时只读查询，当前条件下暂无匹配记录（0 条）。"

    if len(rows) == 1:
        parts = [f"{col_labels.get(c, c)}为 {rows[0].get(c)}" for c in columns[:6]]
        return f"查询结果：{'，'.join(parts)}。"

    # Multi-row: pick first text label column and first non-ID numeric metric column
    cat_cols = [
        c
        for c in columns
        if not isinstance(next((r.get(c) for r in rows if r.get(c) is not None), None), (int, float))
    ]
    num_cols = [
        c
        for c in columns
        if isinstance(next((r.get(c) for r in rows if r.get(c) is not None), None), (int, float))
        and not isinstance(next((r.get(c) for r in rows if r.get(c) is not None), None), bool)
    ]
    metric_col = next((c for c in num_cols if not _is_id_column(c)), num_cols[0] if num_cols else None)
    if cat_cols and metric_col:
        lbl_col = cat_cols[0]
        metric_lbl = col_labels.get(metric_col, metric_col)
        top_snippets = [
            f"{r.get(lbl_col)}（{metric_lbl} {r.get(metric_col)}）"
            for r in rows[:3]
        ]
        return f"共查询到 {len(rows)} 条记录，排名前列为：{'、'.join(top_snippets)}。"

    return f"已完成实时只读查询，共返回 {len(rows)} 条统计结果。"


class QueryAgent:
    """LangGraph-powered dual-engine query agent."""

    def __init__(
        self,
        settings: Settings,
        catalog: SemanticCatalog,
        retriever: SemanticRetriever,
        guard: SqlGuard,
        db: DatabaseClient,
        themes: ThemeExecutor,
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.retriever = retriever
        self.guard = guard
        self.db = db
        self.themes = themes
        self._graph = self._build_graph()

    def _build_graph(self):
        builder = StateGraph(AgentState)

        builder.add_node("complete_question", self._node_complete_question)
        builder.add_node("route", self._node_route)
        builder.add_node("execute_theme", self._node_execute_theme)
        builder.add_node("handle_chitchat", self._node_chitchat)
        builder.add_node("retrieve_semantic", self._node_retrieve_semantic)
        builder.add_node("generate_sql", self._node_generate_sql)
        builder.add_node("validate_sql", self._node_validate_sql)
        builder.add_node("execute_sql", self._node_execute_sql)
        builder.add_node("repair_sql", self._node_repair_sql)
        builder.add_node("render_text2sql", self._node_render_text2sql)

        builder.set_entry_point("complete_question")
        builder.add_edge("complete_question", "route")
        builder.add_conditional_edges(
            "route",
            self._route_branch,
            {
                "theme": "execute_theme",
                "text2sql": "retrieve_semantic",
                "chitchat": "handle_chitchat",
            },
        )
        builder.add_edge("execute_theme", END)
        builder.add_edge("handle_chitchat", END)

        builder.add_edge("retrieve_semantic", "generate_sql")
        builder.add_edge("generate_sql", "validate_sql")
        builder.add_conditional_edges(
            "validate_sql",
            self._after_validate,
            {
                "execute": "execute_sql",
                "repair": "repair_sql",
                "render": "render_text2sql",
            },
        )
        builder.add_conditional_edges(
            "execute_sql",
            self._after_execute,
            {
                "repair": "repair_sql",
                "render": "render_text2sql",
            },
        )
        builder.add_edge("repair_sql", "validate_sql")
        builder.add_edge("render_text2sql", END)

        return builder.compile()

    def run(
        self,
        question: str,
        session_context: dict[str, Any] | None = None,
        recent_turns: list[dict[str, str]] | None = None,
        org_context: OrgContext | None = None,
        on_stage: StageCallback | None = None,
        on_trace: TraceCallback | None = None,
    ) -> dict[str, Any]:
        """Run the LangGraph pipeline synchronously, invoking optional stage/trace hooks."""
        self._stage_cb = on_stage
        self._trace_cb = on_trace
        try:
            initial: AgentState = {
                "question": question.strip(),
                "session_context": dict(session_context or {}),
                "recent_turns": list(recent_turns or []),
                "org_context": org_context,
                "repair_attempts": 0,
                "llm_skipped": False,
                "traces": [],
            }
            final_state = self._graph.invoke(initial)
            return dict(final_state)
        finally:
            self._stage_cb = None
            self._trace_cb = None

    def _emit_stage(self, stage: str, label: str) -> None:
        if getattr(self, "_stage_cb", None):
            self._stage_cb(stage, label)

    def _record_trace(self, traces: list[TraceItem], item: TraceItem) -> list[TraceItem]:
        new_traces = [*traces, item]
        if getattr(self, "_trace_cb", None):
            self._trace_cb(item)
        return new_traces

    # ------------------------------------------------------------------
    # Graph Nodes
    # ------------------------------------------------------------------
    def _node_complete_question(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._emit_stage("thinking", "正在结合会话上下文理解查询意图...")

        q = state["question"]
        prev_ctx = state.get("session_context") or {}
        filters = self.themes.parse_filters(q, prev_ctx, state.get("org_context"))
        updated_ctx = filters.to_context_dict()

        inherited_parts: list[str] = []
        if filters.org_name and filters.org_name not in q and filters.org_name[:-1] not in q:
            inherited_parts.append(filters.org_name)
        if prev_ctx.get("time_label") and not any(
            k in q for k in ("本月", "上月", "本季", "今年", "近", "202")
        ):
            inherited_parts.append(filters.time_label)
        if filters.person_name and filters.person_name not in q:
            inherited_parts.append(f"对象:{filters.person_name}")

        rewritten = f"{' '.join(inherited_parts)} {q}".strip() if inherited_parts else q
        dur = int((time.perf_counter() - t0) * 1000)

        trace = TraceItem(
            step="complete_question",
            title="上下文意图补全",
            status="done",
            duration_ms=dur,
            detail={
                "rewritten_question": rewritten,
                "inherited_context": {
                    "org_name": filters.org_name,
                    "time_range": updated_ctx.get("time_range"),
                    "person_name": filters.person_name,
                    "person_code": filters.person_code,
                },
            },
        )
        traces = self._record_trace(state.get("traces", []), trace)
        return {
            "filters": filters,
            "updated_context": updated_ctx,
            "rewritten_question": rewritten,
            "traces": traces,
        }

    def _node_route(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._emit_stage("routing", "正在路由至最佳查询引擎...")

        q = state["question"]
        rewritten = state.get("rewritten_question") or q
        q_lower = q.lower()

        route: Literal["theme", "text2sql", "chitchat"] = "text2sql"
        theme_id: str | None = None

        has_domain = any(h in q for h in _DOMAIN_HINTS) or bool(_TABLE_LITERAL_RE.search(q))
        is_greeting = any(p in q_lower for p in _CHITCHAT_PATTERNS) and not has_domain

        q_stripped = q.strip().rstrip("？?。！!")
        preset_prompts: dict[str, str] = {}
        theme_labels: dict[str, str] = {}
        for t in self.catalog.themes:
            tid = str(t.get("id") or "")
            if t.get("prompt") and tid:
                preset_prompts[str(t["prompt"]).strip().rstrip("？?。！!")] = tid
            if t.get("label") and tid:
                theme_labels[str(t["label"]).strip()] = tid
        for kpi in self.catalog.overview_kpis:
            kp = str(kpi.get("prompt", "")).strip().rstrip("？?。！!")
            if kp and kp not in preset_prompts:
                mapped = self._classify_theme(kp)
                if mapped:
                    preset_prompts[kp] = mapped

        filters = state.get("filters")
        has_person = bool(filters and (filters.person_name or filters.person_code))

        if is_greeting or (not has_domain and len(q_stripped) <= 12):
            route = "chitchat"
        elif q_stripped in preset_prompts:
            # 1. Exact match to a preset KPI card or theme chip prompt
            route = "theme"
            theme_id = preset_prompts[q_stripped]
        elif q_stripped in theme_labels:
            # Direct call by official theme name (e.g. "指标分布", "在矫概览")
            route = "theme"
            theme_id = theme_labels[q_stripped]
        elif has_person and not _TABLE_LITERAL_RE.search(q):
            # 2. Explicit person-scoped lookup: only route to personal theme when asking about location/check-in or plan
            if any(k in q for k in _PERSON_PLAN_HINTS):
                route = "theme"
                theme_id = "plan"
            elif any(k in q for k in _PERSON_LOCATION_HINTS):
                route = "theme"
                theme_id = "location"
            else:
                # Other personal dimensions (e.g. 鲁唐翠最近请假记录 / 月度考核) -> hand to Text-to-SQL!
                route = "text2sql"
        elif self.settings.llm_configured:
            # When real LLM is configured: strictly narrow theme route to short direct theme/follow-up with NO residual unknown entities
            classified = self._classify_theme(rewritten)
            is_short_direct_theme = (
                classified is not None
                and len(q_stripped) <= 18
                and not _TABLE_LITERAL_RE.search(q)
                and not _OPEN_ANALYSIS_RE.search(q_stripped)
                and not _has_unknown_residual_entity(q_stripped)
            )
            if is_short_direct_theme:
                route = "theme"
                theme_id = classified
            else:
                route = "text2sql"
        elif (
            _TABLE_LITERAL_RE.search(q)
            or any(h in q_lower for h in _ADHOC_TEXT2SQL_HINTS)
            or ("占比" in q and not any(k in q for k in ("危险性评估指标", "指标分布", "三级指标")))
        ):
            route = "text2sql"
        else:
            theme_id = self._classify_theme(rewritten)
            if theme_id is not None:
                route = "theme"
            else:
                route = "text2sql"

        dur = int((time.perf_counter() - t0) * 1000)
        trace = TraceItem(
            step="route",
            title="意图路由决策",
            status="done",
            duration_ms=dur,
            detail={"route": route, "theme_id": theme_id},
        )
        traces = self._record_trace(state.get("traces", []), trace)
        return {"route": route, "theme_id": theme_id, "traces": traces}

    @staticmethod
    def _classify_theme(text: str) -> str | None:
        # Order matters: more specific themes before broad overview
        if any(k in text for k in ("指标分布", "危险性评估指标", "三级指标", "文化程度的数量", "文化程度占比", "ind_")):
            return "indicator"
        if any(k in text for k in ("调查评估", "委托来源", "审前调查")):
            return "investigation"
        if any(k in text for k in ("矫正方案", "帮扶方案", "方案详情")):
            return "plan"
        if any(k in text for k in ("危险性评估", "风险等级", "高风险", "评估报告")):
            return "risk"
        if any(k in text for k in ("定位", "打卡", "缺卡", "越界", "超时", "定位预警", "基站")):
            return "location"
        if any(k in text for k in ("收解矫", "执行地变更", "迁入迁出", "减少原因", "人员减少", "解矫", "移出", "终止矫正")):
            return "change"
        if any(k in text for k in ("日常监管", "公益活动", "社区服务", "集中教育", "电话报告", "实地走访", "个别谈话", "当面报告", "请假", "外呼")):
            return "supervision"
        if any(k in text for k in ("人员画像", "矫正类别分布", "罪名分布", "缓刑", "管制", "假释")):
            return "portrait"
        if any(k in text for k in ("在矫概览", "在矫概况", "在矫人数", "在矫排名", "新增在矫", "增加来源", "各区在矫", "在管概况", "在管人数", "在册人数", "在矫情况", "在矫统计")):
            return "overview"
        return None

    @staticmethod
    def _route_branch(state: AgentState) -> str:
        return state.get("route", "text2sql")

    def _node_execute_theme(self, state: AgentState) -> dict[str, Any]:
        theme_id = state.get("theme_id") or "overview"
        self._emit_stage("executing_sql", f"正在执行「{theme_id}」主题实时统计...")

        card, theme_traces = self.themes.execute_theme(
            theme_id=theme_id,
            question=state["question"],
            filters=state["filters"],
        )
        traces = list(state.get("traces", []))
        for tr in theme_traces:
            traces = self._record_trace(traces, tr)

        self._emit_stage("rendering", "正在汇总统计结果与可视化卡片...")
        return {"card": card, "summary": card.summary, "traces": traces}

    def _node_chitchat(self, state: AgentState) -> dict[str, Any]:
        self._emit_stage("rendering", "正在整理可查询范围...")
        card = ResultCardPayload(
            title="广州社区矫正智能问数助手",
            scope_note="面向广州市社区矫正业务只读数据，支持结构化业务主题统计与开放式自然语言问数分析。",
            summary=(
                "你好！我可以帮你查询全市或各区的在矫概况、人员画像、收解矫与执行地变更、"
                "日常监管（公益活动/集中教育/谈话走访/电话报告/请假）、定位与预警（支持个人打卡检索与重名消歧），"
                "以及危险性评估与 48 项指标分布。你可以直接点击下方推荐问题开始。"
            ),
            meta=["广州市司法局", "智能问数助手", "只读业务库"],
            data_status="live",
            blocks=[],
            suggestions=[
                "本月在矫概况和各区在矫排名",
                "本季度收解矫、迁入迁出和减少原因",
                "本月日常监管、教育活动和电话报告统计",
                "本月定位预警概况和各区定位明细",
                "本月危险性评估指标：文化程度的数量和占比",
            ],
        )
        return {"card": card, "summary": card.summary}

    def _node_retrieve_semantic(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._emit_stage("retrieving", "正在从 40 表语义层混合召回候选表与业务口径...")

        rewritten = state.get("rewritten_question") or state["question"]
        ret = self.retriever.retrieve(
            question=rewritten,
            dialect=self.settings.db_dialect,
            top_k=10,
        )
        dur = int((time.perf_counter() - t0) * 1000)

        term_names = [t.get("term", "") for t in ret.matched_terms if t.get("term")]
        trace = TraceItem(
            step="retrieve_semantic",
            title="语义召回与 M-Schema 拼装",
            status="done",
            duration_ms=dur,
            detail={
                "tables": ret.tables,
                "table_scores": ret.table_scores,
                "terms": term_names,
                "retrieval_mode": ret.retrieval_mode,
                "example_count": len(ret.examples),
            },
        )
        traces = self._record_trace(state.get("traces", []), trace)
        return {
            "retrieved_tables": ret.tables,
            "table_scores": ret.table_scores,
            "matched_terms": term_names,
            "retrieval_mode": ret.retrieval_mode,
            "m_schema": ret.m_schema,
            "examples": ret.examples,
            "traces": traces,
        }

    def _node_generate_sql(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        if not self.settings.llm_configured:
            trace = TraceItem(
                step="generate_sql",
                title="Text-to-SQL 生成（未配置 LLM）",
                status="skipped",
                duration_ms=int((time.perf_counter() - t0) * 1000),
                detail={
                    "reasoning": "当前 .env 尚未配置有效 LLM_API_KEY，跳过 SQL 生成并展示语义选表透视结果。",
                },
            )
            traces = self._record_trace(state.get("traces", []), trace)
            return {"llm_skipped": True, "sql": "", "traces": traces}

        self._emit_stage("generating_sql", "正在结合 M-Schema 与业务口径生成只读 SQL...")
        prompt = self._build_sql_prompt(
            question=state.get("rewritten_question") or state["question"],
            m_schema=state.get("m_schema", ""),
            examples=state.get("examples", []),
            filters=state.get("filters"),
        )
        try:
            raw = self._call_llm(prompt)
            sql, reasoning = extract_xml_sql(raw)
            dur = int((time.perf_counter() - t0) * 1000)
            trace = TraceItem(
                step="generate_sql",
                title="生成候选只读 SQL",
                status="done",
                duration_ms=dur,
                detail={"sql": sql, "reasoning": reasoning},
            )
            traces = self._record_trace(state.get("traces", []), trace)
            return {"sql": sql, "sql_reasoning": reasoning, "llm_skipped": False, "traces": traces}
        except Exception as exc:
            dur = int((time.perf_counter() - t0) * 1000)
            trace = TraceItem(
                step="generate_sql",
                title="LLM SQL 生成失败",
                status="error",
                duration_ms=dur,
                detail={"error": str(exc)},
            )
            traces = self._record_trace(state.get("traces", []), trace)
            return {"sql": "", "last_error": f"LLM 调用失败：{exc}", "traces": traces}

    def _node_validate_sql(self, state: AgentState) -> dict[str, Any]:
        if state.get("llm_skipped") or not state.get("sql"):
            return {"guard_ok": False}

        t0 = time.perf_counter()
        self._emit_stage("validating_sql", "正在执行 AST 只读安全护栏与白名单校验...")
        g: GuardResult = self.guard.validate_and_rewrite(
            raw_sql=state["sql"],
            dialect=self.settings.db_dialect,
            org_context=state.get("org_context"),
        )
        dur = int((time.perf_counter() - t0) * 1000)
        trace = TraceItem(
            step="validate_sql",
            title="AST 安全护栏校验",
            status="done" if g.ok else "error",
            duration_ms=dur,
            detail={
                "sql": g.sql,
                "tables": g.tables_referenced,
                "guard_checks": g.checks,
                "error": g.error,
            },
        )
        traces = self._record_trace(state.get("traces", []), trace)
        return {
            "sql": g.sql if g.ok else state["sql"],
            "guard_ok": g.ok,
            "guard_checks": g.checks,
            "guard_hints": g.hints,
            "last_error": None if g.ok else g.error,
            "traces": traces,
        }

    @staticmethod
    def _after_validate(state: AgentState) -> str:
        if state.get("llm_skipped"):
            return "render"
        if state.get("guard_ok"):
            return "execute"
        if state.get("sql") and state.get("repair_attempts", 0) < 2 and state.get("last_error"):
            return "repair"
        return "render"

    def _node_execute_sql(self, state: AgentState) -> dict[str, Any]:
        self._emit_stage("executing_sql", "正在只读执行查询...")
        if not self.db.settings.db_configured:
            err = "业务数据库未配置（请在项目根目录 .env 中配置只读数据库参数）"
            trace = TraceItem(
                step="execute_sql",
                title="执行只读 SQL（数据库未配置）",
                status="skipped",
                detail={"sql": state.get("sql", ""), "error": err},
            )
            traces = self._record_trace(state.get("traces", []), trace)
            return {"last_error": err, "traces": traces}

        try:
            res = self.db.execute_readonly(state["sql"])
            trace = TraceItem(
                step="execute_sql",
                title="执行只读 SQL 查询",
                status="done",
                duration_ms=res.duration_ms,
                detail={
                    "sql": state["sql"],
                    "row_count": res.row_count,
                },
            )
            traces = self._record_trace(state.get("traces", []), trace)
            return {
                "rows": res.rows,
                "columns": res.columns,
                "last_error": None,
                "traces": traces,
            }
        except Exception as exc:
            err = str(exc)
            trace = TraceItem(
                step="execute_sql",
                title="SQL 执行报错（准备自修复）",
                status="error",
                detail={"sql": state.get("sql", ""), "error": err},
            )
            traces = self._record_trace(state.get("traces", []), trace)
            return {"last_error": err, "traces": traces}

    @staticmethod
    def _after_execute(state: AgentState) -> str:
        if state.get("last_error") and state.get("repair_attempts", 0) < 2 and state.get("db_repairable", True):
            if "数据库未配置" in str(state.get("last_error")):
                return "render"
            return "repair"
        return "render"

    def _node_repair_sql(self, state: AgentState) -> dict[str, Any]:
        attempt = state.get("repair_attempts", 0) + 1
        t0 = time.perf_counter()
        self._emit_stage("repairing_sql", f"正在进行第 {attempt} 轮 SQL 自动修复...")

        if not self.settings.llm_configured:
            return {"repair_attempts": 2}

        hints = "\n".join(f"- {h}" for h in (state.get("guard_hints") or []))
        repair_prompt = (
            f"你之前生成的 {self.settings.db_dialect} 只读 SQL 未通过安全护栏或数据库执行失败。\n"
            f"【用户问题】{state.get('rewritten_question') or state['question']}\n"
            f"【原 SQL】\n{state.get('sql', '')}\n"
            f"【报错信息】\n{state.get('last_error', '')}\n"
            f"{'【修复建议】\n' + hints if hints else ''}\n"
            f"【参考 M-Schema】\n{state.get('m_schema', '')}\n\n"
            "请严格遵守表名大小写、软删除列名、禁止无 time 条件扫 t_sj_localinfo、仅单条只读 SELECT 的规则；"
            "所有 SELECT 输出列必须使用简洁中文业务别名（如 AS 区县、AS 人数），英文枚举码值须用 CASE WHEN 转为中文。\n"
            "按以下 XML 格式返回修复后的 SQL：\n"
            "<reasoning>简要说明修复原因</reasoning>\n<sql>修复后的单条 SELECT SQL</sql>"
        )
        try:
            raw = self._call_llm(repair_prompt)
            fixed_sql, reasoning = extract_xml_sql(raw)
            dur = int((time.perf_counter() - t0) * 1000)
            trace = TraceItem(
                step="repair_sql",
                title=f"第 {attempt} 轮 SQL 自动修复",
                status="repaired",
                duration_ms=dur,
                detail={"sql": fixed_sql, "reasoning": reasoning, "error": state.get("last_error")},
            )
            traces = self._record_trace(state.get("traces", []), trace)
            return {
                "sql": fixed_sql,
                "sql_reasoning": reasoning,
                "repair_attempts": attempt,
                "traces": traces,
            }
        except Exception as exc:
            dur = int((time.perf_counter() - t0) * 1000)
            trace = TraceItem(
                step="repair_sql",
                title=f"第 {attempt} 轮修复调用失败",
                status="error",
                duration_ms=dur,
                detail={"error": str(exc)},
            )
            traces = self._record_trace(state.get("traces", []), trace)
            return {"repair_attempts": 2, "last_error": str(exc), "traces": traces}

    def _node_render_text2sql(self, state: AgentState) -> dict[str, Any]:
        self._emit_stage("rendering", "正在组装查询结果卡片...")
        q = state["question"]
        tables = state.get("retrieved_tables") or []
        terms = state.get("matched_terms") or []
        scores = state.get("table_scores") or {}

        # Graceful degradation when LLM API Key is not configured
        if state.get("llm_skipped"):
            table_rows = [
                {
                    "table_name": t,
                    "business_name": self.catalog.table_map.get(t, {}).get("business_name", ""),
                    "domain": self.catalog.table_map.get(t, {}).get("domain", ""),
                    "score": round(scores.get(t, 0.0), 3),
                }
                for t in tables
            ]
            card = ResultCardPayload(
                title=f"语义召回透视：{q[:36]}",
                scope_note="当前环境尚未配置 LLM API Key，开放式 Text-to-SQL 自动跳过大模型生成，但已完成 40 表混合检索与业务口径对齐。",
                summary=(
                    f"已为问题「{q}」召回 {len(tables)} 张候选白名单表"
                    f"（首选：{', '.join(tables[:3]) or '无'}），命中业务术语：{', '.join(terms) or '无'}。"
                    "配置 `.env` 中的 LLM_API_KEY 后即可自动生成并执行只读 SQL。"
                ),
                meta=[
                    state["filters"].org_name or "广州市司法局",
                    state["filters"].time_label,
                    f"语义召回（{state.get('retrieval_mode', 'hybrid_lexical_tfidf')}）",
                ],
                data_status="partial",
                notice="当前尚未配置 LLM API Key，已展示选表与语义召回透视结果；配置 `.env` 后即可开启开放式 Text-to-SQL。",
                blocks=[
                    {
                        "type": "table",
                        "title": "语义层候选表召回结果（Top-10）",
                        "columns": [
                            {"key": "table_name", "label": "白名单表名", "align": "left"},
                            {"key": "business_name", "label": "业务名称", "align": "left"},
                            {"key": "domain", "label": "所属域", "align": "center"},
                            {"key": "score", "label": "混合相关度", "align": "right"},
                        ],
                        "rows": table_rows,
                    }
                ],
                suggestions=[
                    "本月在矫概况和各区在矫排名",
                    "本季度收解矫、迁入迁出和减少原因",
                    "本月日常监管、教育活动和电话报告统计",
                ],
            )
            return {"card": card, "summary": card.summary}

        # Error state after retries or DB offline
        if state.get("last_error"):
            card = ResultCardPayload(
                title=f"查询未完成：{q[:36]}",
                scope_note="开放式 Text-to-SQL 经安全护栏校验或数据库执行未通过，已停止执行以保障只读安全。",
                summary=f"未能完成查询「{q}」，原因：{state['last_error']}",
                meta=[state["filters"].org_name or "广州市司法局", state["filters"].time_label, "开放式 Text-to-SQL"],
                data_status="partial",
                notice=f"查询受阻：{state['last_error']}",
                blocks=[],
                suggestions=["本月在矫概况和各区在矫排名", "本月定位预警概况和各区定位明细"],
            )
            return {"card": card, "summary": card.summary}

        # Successful Text-to-SQL execution -> 100% Chinese column labels, enum values, charts & summary
        raw_rows = state.get("rows") or []
        columns = state.get("columns") or []
        _, localized_rows, col_labels = localize_query_result(columns, raw_rows, catalog=self.catalog)
        blocks: list[dict[str, Any]] = []

        chart_block = recommend_echarts_block(columns, localized_rows, title="动态统计图表", col_labels=col_labels)
        if chart_block:
            blocks.append(chart_block)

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

        summary = build_text2sql_summary(columns, localized_rows, col_labels)
        card = ResultCardPayload(
            title=q[:48],
            scope_note=f"基于社区矫正业务只读数据实时生成统计结果，单次最多展示 {self.settings.sql_max_limit} 条记录。",
            summary=summary,
            meta=[state["filters"].org_name or "广州市司法局", state["filters"].time_label, "智能分析（实时库）"],
            data_status="live",
            blocks=blocks,
            suggestions=["本月在矫概况和各区在矫排名", "本月定位预警概况和各区定位明细"],
        )
        return {"card": card, "summary": summary}

    # ------------------------------------------------------------------
    # LLM Helpers
    # ------------------------------------------------------------------
    def _build_sql_prompt(
        self,
        question: str,
        m_schema: str,
        examples: list[dict[str, Any]],
        filters: QueryFilters | None = None,
    ) -> str:
        ex_parts: list[str] = []
        for idx, ex in enumerate(examples[:3], start=1):
            ex_parts.append(f"示例 {idx}：{ex.get('question', '')}\n```sql\n{ex.get('sql', '').strip()}\n```")
        examples_block = "\n\n".join(ex_parts) if ex_parts else "（无额外示例）"

        anchor_date = self.themes.get_data_as_of()
        ctx_lines = [f"- 当前数据基准日期（今天）：{anchor_date}（计算相对日期如“近3天/昨天/本月”请严格以此日期为基准，勿依赖数据库系统时钟 CURDATE()）"]
        if filters is not None:
            if filters.start_date and filters.end_date:
                ctx_lines.append(f"- 已解析时间区间：{filters.start_date} 至 {filters.end_date}")
            elif filters.time_label:
                ctx_lines.append(f"- 已解析时间口径：{filters.time_label}")
            if filters.org_name:
                ctx_lines.append(f"- 已解析区县范围：{filters.org_name}")
            if filters.person_name:
                ctx_lines.append(f"- 已解析对象姓名：{filters.person_name}（请按 t_sj_prisonerinfo.real_name 关联过滤）")
            if filters.person_code:
                ctx_lines.append(f"- 已解析对象编号：{filters.person_code}（请按 t_sj_prisonerinfo.SQJZRYBH 精确过滤）")
        ctx_block = "\n".join(ctx_lines)

        return (
            f"你是广州社区矫正智能问数 SQL 专家，目标数据库方言为 `{self.settings.db_dialect}`。\n"
            "请严格遵守以下规则：\n"
            "1. 仅输出单条只读 SELECT / WITH...SELECT 语句，严禁 DML/DDL 或系统元数据查询。\n"
            "2. 所有表名必须严格按 M-Schema 中的原始大小写书写（lower_case_table_names=0）。\n"
            "3. 严格遵守各表软删除列名规范（如 `delete`=0、id_delete=0、isDel=0、is_del=0、del=0、deleted=0）；统计解矫/移出/终止必须用 is_del=1。\n"
            "4. 查定位异常首选 t_sj_localinfo_check；若必须查 t_sj_localinfo，WHERE 中必须包含 time 时间区间条件。\n"
            + (
                "5. 禁止输出真实姓名/身份证号/手机号等明文 PII 字段，统计聚合优先。\n"
                if self.settings.mask_pii
                else "5. 当前处于测试环境（MASK_PII=false），允许按需展示对象姓名与社区矫正人员编号。\n"
            )
            + "6. 所有 SELECT 输出列必须使用简洁易懂的中文业务别名（例如 AS 区县、AS 司法所、AS 管理级别、AS 人数、AS 申请次数、AS 月份、AS 结束类型、AS 时长_小时），严禁直接输出英文字段名或 cnt/total_cnt 等英文缩写。\n"
            + "7. 所有英文枚举码值（如 NORMAL_EXPIRE/TRANSFER/TERMINATE/SUSPEND/APPROVED/CITY_IN 等）必须在 SQL 中用 CASE WHEN 翻译为中文业务名称，严禁在查询结果中暴露英文枚举代码。\n"
            + "8. 请先在 <reasoning> 标签内完成自检（确认表名、软删除列、关联键、中文别名与过滤口径），再在 <sql> 标签内给出最终 SQL。\n\n"
            f"{m_schema}\n\n"
            f"【参考 Few-Shot 示例】\n{examples_block}\n\n"
            f"【当前数据基准日期与已解析条件】\n{ctx_block}\n\n"
            f"【用户问题】\n{question}\n\n"
            "请严格按以下格式输出：\n"
            "<reasoning>自检步骤</reasoning>\n"
            "<sql>单条只读 SQL</sql>"
        )

    def _call_llm(self, prompt: str) -> str:
        client = OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
            timeout=self.settings.llm_timeout_sec,
        )
        resp = client.chat.completions.create(
            model=self.settings.llm_model,
            temperature=0.0,
            messages=[
                {"role": "system", "content": "你是严谨的司法行政社区矫正只读 SQL 生成专家。"},
                {"role": "user", "content": prompt},
            ],
        )
        return (resp.choices[0].message.content or "").strip()
