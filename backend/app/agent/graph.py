"""V2 Agentic LangGraph orchestrator: fast intent & schema link, Value Linking, adaptive single/dual-candidate reasoning SQL + Judge + Critic, and AI report synthesis."""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, wait as futures_wait
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, TypedDict

from langgraph.graph import END, StateGraph

from app.agent.intent import IntentPlan, IntentPlanner
from app.agent.synthesizer import (
    ReportSynthesizer,
    assemble_report_card,
    build_smart_echarts_block,
)
from app.config import Settings
from app.db.engine import DatabaseClient
from app.db.guard import GuardResult, SqlGuard, strip_sql_fences
from app.llm.client import LLMRouterClient, ReasoningResponse, extract_json_object
from app.schemas import OrgContext, ResultCardPayload, TraceItem
from app.semantic.loader import SemanticCatalog
from app.semantic.retriever import SemanticRetriever
from app.semantic.themes import GZ_DISTRICTS, QueryFilters, ThemeExecutor, strip_time_expressions
from app.semantic.value_linker import ValueLinker, ValueLinkResult

StageCallback = Callable[[str, str], None]
TraceCallback = Callable[[TraceItem], None]

_SQL_XML_RE = re.compile(r"<sql>\s*(.*?)\s*</sql>", flags=re.IGNORECASE | re.DOTALL)
_REASON_XML_RE = re.compile(r"<reasoning>\s*(.*?)\s*</reasoning>", flags=re.IGNORECASE | re.DOTALL)
_META_XML_RE = re.compile(r"<meta>\s*(.*?)\s*</meta>", flags=re.IGNORECASE | re.DOTALL)
_VERDICT_XML_RE = re.compile(r"<verdict>\s*(.*?)\s*</verdict>", flags=re.IGNORECASE | re.DOTALL)
_WINNER_XML_RE = re.compile(r"<winner>\s*([AB])\s*</winner>", flags=re.IGNORECASE)
_JUDGE_REASON_XML_RE = re.compile(r"<reason>\s*(.*?)\s*</reason>", flags=re.IGNORECASE | re.DOTALL)
_JUDGE_SYSTEM_PROMPT = (
    "你是资深 SQL 架构裁判。请对照用户问题、两套候选只读 SQL 及真实前 8 行结果，"
    "快速裁决业务口径更准确、无 1:N 重复计数膨胀、列别名更清晰的一套。"
    '严格输出 JSON：{"winner": "A" 或 "B", "reason": "1~2句简洁中文择优理由（不含表名敏感凭据）"}。'
)
_TABLE_LITERAL_RE = re.compile(
    r"\b(?:t_sj[a-z0-9_]*|t_sfdn_[a-z0-9_]+|t_sys_[a-z0-9_]+|correction_[a-z0-9_]+|st_data_[a-z0-9_]+|qrtz_[a-z0-9_]+)\b",
    re.IGNORECASE,
)
_WRITE_INTENT_RE = re.compile(
    r"(?:\b(?:DROP|DELETE|UPDATE|INSERT|TRUNCATE|ALTER|GRANT|REVOKE)\s+(?:TABLE|FROM|INTO|DATABASE|USER)?\b|"
    r"(?:帮我|请|执行|直接)?(?:删除|删掉|清空|修改|更新|篡改|插入|写入|导出文件)\s*(?:数据|记录|表|主档|所有|全表))",
    re.IGNORECASE,
)

_HAS_CHINESE_RE = re.compile(r"[\u4e00-\u9fff]")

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
    """Detect residual unknown entities (retained utility for tests and safety checks)."""
    s = strip_time_expressions(question)
    for d in GZ_DISTRICTS:
        s = s.replace(d, " ").replace(d[:-1], " ")
    for tok in _THEME_PHRASE_TOKENS:
        s = s.replace(tok, " ")
    for tok in _FILLER_TOKENS:
        s = s.replace(tok, " ")
    residual = re.sub(r"[\s，,。\.？?！!：:；;（）()\[\]“”\"'·\-_/]+", "", s)
    return len(residual) >= 2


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

    if _HAS_CHINESE_RE.search(raw):
        cleaned = re.sub(r"_小时$", "（小时）", raw)
        cleaned = re.sub(r"_分钟$", "（分钟）", cleaned)
        cleaned = re.sub(r"_百分比$", "（%）", cleaned)
        cleaned = re.sub(r"_元$", "（元）", cleaned)
        cleaned = re.sub(r"_(?:cnt|count|num|name|label)$", "", cleaned, flags=re.IGNORECASE)
        return cleaned.replace("_", " ").strip() or ("统计指标" if is_numeric else "分类项")

    low = raw.lower()
    if low in _COLUMN_ALIAS_ZH:
        return _COLUMN_ALIAS_ZH[low]

    if catalog is not None:
        for tbl in catalog.tables:
            for col in tbl.get("core_columns", []):
                if str(col.get("name", "")).lower() == low:
                    comment = str(col.get("comment", "")).strip()
                    if comment and _HAS_CHINESE_RE.search(comment):
                        short = re.split(r"[（(:：，,；;]", comment)[0].strip()
                        if short and _HAS_CHINESE_RE.search(short):
                            return short[:14]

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
    """Return localized Chinese column labels, localized row dicts, and col->label map."""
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
    """Backwards-compatible smart chart recommendation wrapper."""
    labels = col_labels or {c: localize_column_label(c) for c in columns}
    blk = build_smart_echarts_block(
        columns=columns,
        rows=rows,
        col_labels=labels,
        chart_preference=None,
        title=title,
    )
    if blk and blk.get("chart_type") == "donut":
        # Keep backwards-compatible pie/bar labels when called directly without synthesizer
        blk["chart_type"] = "pie"
    return blk


def build_text2sql_summary(
    columns: list[str],
    rows: list[dict[str, Any]],
    col_labels: dict[str, str],
) -> str:
    """Deterministic grounded Chinese summary fallback."""
    if not rows:
        return "已完成实时只读查询，当前条件下暂无匹配记录（0 条）。"
    if len(rows) == 1:
        parts = [f"{col_labels.get(c, c)}为 {rows[0].get(c)}" for c in columns[:6]]
        return f"查询结果：{'，'.join(parts)}。"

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
        top_snippets = [f"{r.get(lbl_col)}（{metric_lbl} {r.get(metric_col)}）" for r in rows[:3]]
        return f"共查询到 {len(rows)} 条记录，排名前列为：{'、'.join(top_snippets)}。"

    return f"已完成实时只读查询，共返回 {len(rows)} 条统计结果。"


def extract_xml_sql(content: str) -> tuple[str, str]:
    """Parse <reasoning> and <sql> tags from LLM output with safe unclosed-tag & SELECT fallback."""
    text = content or ""
    reasoning = ""
    m_reason = _REASON_XML_RE.search(text)
    if m_reason:
        reasoning = m_reason.group(1).strip()

    m_sql = _SQL_XML_RE.search(text)
    if m_sql:
        return strip_sql_fences(m_sql.group(1)), reasoning

    # Fallback 1: unclosed <sql> tag (e.g. response cut off before </sql>)
    m_open_sql = re.search(r"<sql>\s*(.*)", text, flags=re.IGNORECASE | re.DOTALL)
    if m_open_sql:
        raw_tail = re.split(r"</?(?:meta|reasoning)\b", m_open_sql.group(1), maxsplit=1, flags=re.IGNORECASE)[0]
        cleaned = strip_sql_fences(raw_tail)
        if cleaned:
            return cleaned, reasoning

    # Fallback 2: fenced ```sql ... ```
    m_fence = re.search(r"```(?:sql)?\s*(.*?)\s*```", text, flags=re.IGNORECASE | re.DOTALL)
    if m_fence:
        return strip_sql_fences(m_fence.group(1)), reasoning

    # Fallback 3: raw SELECT / WITH...SELECT without XML wrapper
    stripped_meta = re.sub(r"<meta>.*?(?:</meta>|$)", "", text, flags=re.IGNORECASE | re.DOTALL)
    stripped_reason = re.sub(r"<reasoning>.*?(?:</reasoning>|$)", "", stripped_meta, flags=re.IGNORECASE | re.DOTALL)
    m_stmt = re.search(r"\b(?:WITH|SELECT)\b[\s\S]*", stripped_reason, flags=re.IGNORECASE)
    if m_stmt:
        return strip_sql_fences(m_stmt.group(0)), reasoning

    return strip_sql_fences(stripped_reason), reasoning


def extract_xml_meta(content: str) -> dict[str, Any] | None:
    """Parse optional <meta>{...}</meta> report metadata embedded in SQL generation output."""
    m_meta = _META_XML_RE.search(content or "")
    if not m_meta:
        return None
    try:
        parsed = extract_json_object(m_meta.group(1))
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


@dataclass
class CandidateRun:
    label: str
    strategy: str
    sql: str = ""
    status: Literal["ok", "error"] = "error"
    columns: list[str] = field(default_factory=list)
    rows: list[dict[str, Any]] = field(default_factory=list)
    row_count: int = 0
    duration_ms: int = 0
    error: str | None = None
    reasoning_content: str = ""
    guard_checks: list[str] = field(default_factory=list)
    tables_referenced: list[str] = field(default_factory=list)
    report_meta: dict[str, Any] | None = None

    def to_trace_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "strategy": self.strategy,
            "sql": self.sql,
            "status": self.status,
            "row_count": self.row_count,
            "duration_ms": self.duration_ms,
            "error": self.error,
            "reasoning_content": self.reasoning_content[:1600] if self.reasoning_content else "",
        }


def _rows_signature(rows: list[dict[str, Any]]) -> str:
    """Stable content fingerprint ignoring column alias differences (values sorted per row)."""
    norm: list[list[str]] = []
    for r in rows[:50]:
        vals = sorted(str(v) for v in r.values())
        norm.append(vals)
    norm.sort()
    return json.dumps(norm, ensure_ascii=False)


class AgentState(TypedDict, total=False):
    question: str
    rewritten_question: str
    session_context: dict[str, Any]
    recent_turns: list[dict[str, str]]
    org_context: OrgContext | None
    intent_plan: IntentPlan
    preset_theme_id: str | None
    updated_context: dict[str, Any]
    route: str
    guard_blocked_reason: str | None
    retrieved_tables: list[str]
    table_scores: dict[str, float]
    join_paths: list[str]
    matched_terms: list[str]
    matched_terms_objs: list[dict[str, Any]]
    matched_dicts: list[str]
    retrieval_mode: str
    value_link: ValueLinkResult
    m_schema: str
    examples: list[dict[str, Any]]
    sql: str
    sql_reasoning: str
    reasoning_content: str
    guard_checks: list[str]
    rows: list[dict[str, Any]]
    columns: list[str]
    report_meta: dict[str, Any] | None
    last_error: str | None
    llm_calls: int
    card: ResultCardPayload
    summary: str
    traces: list[TraceItem]


_SCHEMA_LINK_SYSTEM_PROMPT = """你是广州社区矫正智能问数系统的语义选表器。
请根据【40 张白名单核心表全览目录】和【用户问题】，挑选回答该问题所需的最小充分表集合（通常 1~6 张，最多 8 张）。

### 选表硬性规则
1. 只能从下方目录的 40 张白名单表中选择，表名必须 100% 精确区分大小写。
2. 查在矫/解矫/人员属性必选 `t_sj_prisonerinfo`；需要按区县(`org_area`)或司法所(`org_name`)分组/过滤时必选 `t_sfdn_prisonerinfo`。
3. 需要中文罪名/文化程度/请假事由等字典解码时必选 `t_sj_terminal_dict`。
4. 查缺卡/超时/越界/每日定位汇总首选 `t_sj_localinfo_check`（不要盲目选 89 万行大表 `t_sj_localinfo`，除非明确要查单次定位明细/IP与GPS不一致）。
5. 查月度考核达标/学习时长/社区服务时长等 28 项考核指标必选 `t_sj_prisonerinfo_detail`。
6. 严禁输出任何不在目录中的表名。

严格输出 JSON：{"tables": ["table1", "table2"], "reason": "简短中文选表理由"}"""


class QueryAgent:
    """V2 Agentic Text-to-SQL LangGraph orchestrator."""

    def __init__(
        self,
        settings: Settings,
        catalog: SemanticCatalog,
        retriever: SemanticRetriever,
        guard: SqlGuard,
        db: DatabaseClient,
        themes: ThemeExecutor,
        llm: LLMRouterClient | None = None,
        value_linker: ValueLinker | None = None,
        intent_planner: IntentPlanner | None = None,
        synthesizer: ReportSynthesizer | None = None,
    ) -> None:
        self.settings = settings
        self.catalog = catalog
        self.retriever = retriever
        self.guard = guard
        self.db = db
        self.themes = themes
        self.llm = llm or LLMRouterClient(settings)
        self.value_linker = value_linker or ValueLinker(catalog=catalog, db=db, guard=guard)
        self.intent_planner = intent_planner or IntentPlanner(llm=self.llm, catalog=catalog, themes=themes)
        self.synthesizer = synthesizer or ReportSynthesizer(llm=self.llm)
        self._preset_prompt_map: dict[str, str] = self._build_preset_prompt_map()
        self._graph = self._build_graph()

    def _build_preset_prompt_map(self) -> dict[str, str]:
        """Exact prompt & exact theme-label map for the 9 theme chips and 5 overview KPI cards ONLY."""
        mapping: dict[str, str] = {}
        for t in self.catalog.themes:
            tid = str(t.get("id") or "").strip()
            if not tid:
                continue
            prompt = str(t.get("prompt") or "").strip().rstrip("？?。！!")
            label = str(t.get("label") or "").strip().rstrip("？?。！!")
            if prompt:
                mapping[prompt] = tid
            if label:
                mapping[label] = tid

        kpi_theme_map = {
            "in_correction": "overview",
            "monthly_new": "overview",
            "monthly_reduced": "change",
            "location_alerts": "location",
            "risk_assessments": "risk",
        }
        for kpi in self.catalog.overview_kpis:
            kp = str(kpi.get("prompt") or "").strip().rstrip("？?。！!")
            kid = str(kpi.get("id") or "").strip()
            if kp and kp not in mapping and kid in kpi_theme_map:
                mapping[kp] = kpi_theme_map[kid]
        return mapping

    def _build_graph(self):
        builder = StateGraph(AgentState)

        builder.add_node("intent_plan", self._node_intent_plan)
        builder.add_node("execute_preset_theme", self._node_execute_preset_theme)
        builder.add_node("handle_chitchat", self._node_chitchat)
        builder.add_node("handle_clarify", self._node_clarify)
        builder.add_node("handle_missing_source", self._node_missing_source)
        builder.add_node("handle_indicator", self._node_indicator)
        builder.add_node("handle_guard_blocked", self._node_guard_blocked)
        builder.add_node("schema_link", self._node_schema_link)
        builder.add_node("value_link_and_fewshot", self._node_value_link_and_fewshot)
        builder.add_node("render_disambiguation", self._node_render_disambiguation)
        builder.add_node("render_not_found", self._node_render_not_found)
        builder.add_node("render_offline_fallback", self._node_render_offline_fallback)
        builder.add_node("single_generate_and_critic", self._node_single_generate_and_critic)
        builder.add_node("dual_generate_and_judge", self._node_dual_generate_and_judge)
        builder.add_node("synthesize_report", self._node_synthesize_report)

        builder.set_entry_point("intent_plan")
        builder.add_conditional_edges(
            "intent_plan",
            self._route_after_intent,
            {
                "guard_blocked": "handle_guard_blocked",
                "preset_theme": "execute_preset_theme",
                "chitchat": "handle_chitchat",
                "clarify": "handle_clarify",
                "missing_source": "handle_missing_source",
                "indicator": "handle_indicator",
                "data_query": "schema_link",
            },
        )
        builder.add_edge("execute_preset_theme", END)
        builder.add_edge("handle_chitchat", END)
        builder.add_edge("handle_clarify", END)
        builder.add_edge("handle_missing_source", END)
        builder.add_edge("handle_indicator", END)
        builder.add_edge("handle_guard_blocked", END)

        builder.add_edge("schema_link", "value_link_and_fewshot")
        builder.add_conditional_edges(
            "value_link_and_fewshot",
            self._route_after_value_link,
            {
                "disambiguation": "render_disambiguation",
                "not_found": "render_not_found",
                "offline": "render_offline_fallback",
                "single": "single_generate_and_critic",
                "dual": "dual_generate_and_judge",
            },
        )
        builder.add_edge("render_disambiguation", END)
        builder.add_edge("render_not_found", END)
        builder.add_edge("render_offline_fallback", END)
        builder.add_edge("single_generate_and_critic", "synthesize_report")
        builder.add_edge("dual_generate_and_judge", "synthesize_report")
        builder.add_edge("synthesize_report", END)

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
        """Run the V2.1 LangGraph pipeline synchronously, streaming stage & trace callbacks."""
        self._stage_cb = on_stage
        self._trace_cb = on_trace
        calls_before = int(getattr(self.llm, "total_calls", 0))
        try:
            initial: AgentState = {
                "question": question.strip(),
                "session_context": dict(session_context or {}),
                "recent_turns": list(recent_turns or []),
                "org_context": org_context,
                "traces": [],
            }
            final_state = dict(self._graph.invoke(initial))
            calls_after = int(getattr(self.llm, "total_calls", 0))
            final_state["llm_calls"] = max(0, calls_after - calls_before)
            return final_state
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
    # Stage 1: Fast LLM Intent & Slot Planning (+ Upfront Security Check)
    # ------------------------------------------------------------------
    def _check_upfront_security(self, question: str) -> str | None:
        """Deterministically intercept explicit write/DDL requests and banned non-whitelist table references."""
        if _WRITE_INTENT_RE.search(question):
            return "安全护栏已拦截：本系统仅支持只读查询，严禁执行任何删除、修改、插入或结构变更操作。"

        for m in _TABLE_LITERAL_RE.finditer(question):
            tbl = m.group(0)
            if tbl not in self.catalog.table_map:
                lower_map = {t.lower(): t for t in self.catalog.whitelist_tables}
                if tbl.lower() in lower_map:
                    continue  # Case-only difference can proceed and be normalized/validated
                if tbl.lower() == "t_sj_servesentenceuser":
                    return (
                        "安全护栏已拦截：`t_sj_servesentenceuser` 实为消息公告阅读关联表（非矫正对象主档表），"
                        "不在业务白名单内；如需统计当前在矫人数，请直接提问“当前在矫人数”。"
                    )
                return f"安全护栏已拦截：表 `{tbl}` 不在 40 张业务白名单范围内（属备份、日志或非业务误导表），禁止查询。"

        # Explicit full-table scan of 894k-row t_sj_localinfo without any time condition
        if "t_sj_localinfo" in question.lower() and "t_sj_localinfo_check" not in question.lower():
            if any(k in question for k in ("全表", "全部记录", "所有记录", "不加时间", "无时间")):
                return (
                    "性能护栏已拦截：`t_sj_localinfo` 为 89.4 万行定位大表，禁止无时间过滤条件的全表扫描。"
                    "请优先查询每日定位汇总，或补充具体时间区间（如近 7 天、本月）。"
                )
        return None

    def _node_intent_plan(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._emit_stage("thinking", "正在深度理解问题意图、上下文与时间口径...")

        q = state["question"]
        blocked_reason = self._check_upfront_security(q)
        if blocked_reason:
            dur = int((time.perf_counter() - t0) * 1000)
            tr = TraceItem(
                step="validate_sql",
                title="前置只读安全护栏拦截",
                status="error",
                duration_ms=dur,
                detail={"error": blocked_reason, "guard_checks": ["readonly_ast", "whitelist_exact"]},
            )
            return {
                "guard_blocked_reason": blocked_reason,
                "route": "guard_blocked",
                "rewritten_question": q,
                "updated_context": dict(state.get("session_context") or {}),
                "traces": self._record_trace(state.get("traces", []), tr),
            }

        # Exact-match preset fast-path ONLY for the 9 theme buttons and 5 welcome KPI cards (< 250ms, 0 LLM calls).
        # Freeform user questions NEVER trigger fuzzy theme hijacking!
        q_exact = q.strip().rstrip("？?。！!")
        preset_tid = self._preset_prompt_map.get(q_exact)
        if preset_tid is not None:
            filters = self.themes.parse_filters(q, None, state.get("org_context"))
            dur = int((time.perf_counter() - t0) * 1000)
            tr = TraceItem(
                step="complete_question",
                title="快捷主题极速通道",
                status="done",
                duration_ms=dur,
                detail={
                    "rewritten_question": q,
                    "route": "theme",
                    "theme_id": preset_tid,
                    "complexity": "simple",
                },
            )
            return {
                "preset_theme_id": preset_tid,
                "route": "theme",
                "rewritten_question": q,
                "updated_context": filters.to_context_dict(),
                "traces": self._record_trace(state.get("traces", []), tr),
            }

        plan = self.intent_planner.plan(
            question=q,
            session_context=state.get("session_context"),
            recent_turns=state.get("recent_turns"),
            org_context=state.get("org_context"),
        )
        dur = int((time.perf_counter() - t0) * 1000)

        org_name = plan.entities.org_names[0] if plan.entities.org_names else None
        person_name = plan.entities.person_names[0] if plan.entities.person_names else None
        person_code = plan.entities.person_codes[0] if plan.entities.person_codes else None
        updated_ctx = {
            "org_name": org_name,
            "time_range": plan.time_range.label,
            "start_date": plan.time_range.start_date,
            "end_date": plan.time_range.end_date,
            "time_label": plan.time_range.label,
            "person_name": person_name,
            "person_code": person_code,
        }

        route_label = "indicator" if plan.is_indicator_distribution else plan.intent
        tr = TraceItem(
            step="complete_question",
            title="意图理解与40表初选",
            status="done",
            duration_ms=dur,
            detail={
                "rewritten_question": plan.rewritten_question,
                "route": "text2sql" if route_label == "data_query" else route_label,
                "complexity": plan.complexity,
                "tables": plan.tables,
                "entities": plan.entities.model_dump(),
                "time_range": plan.time_range.model_dump(),
            },
        )
        return {
            "intent_plan": plan,
            "rewritten_question": plan.rewritten_question,
            "updated_context": updated_ctx,
            "route": "text2sql" if route_label == "data_query" else route_label,
            "traces": self._record_trace(state.get("traces", []), tr),
        }

    @staticmethod
    def _route_after_intent(state: AgentState) -> str:
        if state.get("guard_blocked_reason"):
            return "guard_blocked"
        if state.get("preset_theme_id"):
            return "preset_theme"
        plan: IntentPlan = state["intent_plan"]
        if plan.is_indicator_distribution:
            return "indicator"
        if plan.intent in ("chitchat", "out_of_scope"):
            return "chitchat"
        if plan.intent == "clarify":
            return "clarify"
        if plan.intent == "missing_source":
            return "missing_source"
        return "data_query"

    def _node_execute_preset_theme(self, state: AgentState) -> dict[str, Any]:
        """Sub-250ms deterministic fast-path exclusively for exact 9 theme buttons & 5 KPI cards."""
        tid = state.get("preset_theme_id") or "overview"
        self._emit_stage("executing_sql", "正在极速统计实时业务主题台账...")
        filters = self.themes.parse_filters(state["question"], None, state.get("org_context"))
        traces = list(state.get("traces", []))
        card, theme_traces = self.themes.execute_theme(tid, state["question"], filters)

        executed_sqls: list[str] = []
        executed_tables: list[str] = []
        for tr in theme_traces:
            traces = self._record_trace(traces, tr)
            if tr.detail.get("sql"):
                executed_sqls.append(str(tr.detail["sql"]))
            for t in tr.detail.get("tables") or []:
                if t not in executed_tables:
                    executed_tables.append(str(t))

        # Backfill representative rows from card blocks for unified telemetry & benchmark assertions
        rows: list[dict[str, Any]] = []
        if card.data_status != "pending_source":
            for blk in card.blocks:
                btype = blk.get("type")
                if btype == "table" and blk.get("rows"):
                    rows = list(blk["rows"])
                    break
                if btype == "indicator_selector" and blk.get("items"):
                    rows = [{"分类": it.get("name"), "人数": it.get("value"), "占比": it.get("percent")} for it in blk["items"]]
                    break
                if btype in ("bars", "donut") and blk.get("items"):
                    rows = [{"分类": it.get("name"), "数值": it.get("value")} for it in blk["items"]]
                    break
            if not rows:
                for blk in card.blocks:
                    if blk.get("type") == "kpi_grid" and blk.get("items"):
                        rows = [{"指标": it.get("label"), "数值": it.get("value")} for it in blk["items"]]
                        break

        return {
            "card": card,
            "summary": card.summary,
            "route": "missing_source" if card.data_status == "pending_source" else "theme",
            "sql": "\n;\n".join(executed_sqls),
            "rows": rows,
            "columns": list(rows[0].keys()) if rows else [],
            "retrieved_tables": executed_tables,
            "traces": traces,
        }

    # ------------------------------------------------------------------
    # Non-SQL Fast Branches (Chitchat / Clarify / Missing Source / Indicator / Security)
    # ------------------------------------------------------------------
    def _node_guard_blocked(self, state: AgentState) -> dict[str, Any]:
        reason = state.get("guard_blocked_reason") or "该请求未通过安全护栏校验，已拒绝执行。"
        card = ResultCardPayload(
            title="安全护栏已拦截本次请求",
            scope_note="本助手严格运行于只读权限与业务白名单安全护栏下，禁止任何写操作、非白名单表访问及无时间范围大表全扫。",
            summary=reason,
            meta=["广州市司法局", "只读安全护栏", "已拦截"],
            data_status="live",
            notice=reason,
            blocks=[],
            suggestions=[
                "本月在矫概况和各区在矫排名",
                "统计各区在矫对象中不同管理级别的人数分布",
                "本月定位预警概况和各区定位明细",
            ],
        )
        return {"card": card, "summary": card.summary}

    def _node_chitchat(self, state: AgentState) -> dict[str, Any]:
        self._emit_stage("rendering", "正在整理可查询范围...")
        plan: IntentPlan = state["intent_plan"]
        is_oos = plan.intent == "out_of_scope"
        summary = (
            "当前提问超出广州社区矫正业务数据问数范围。我可以帮你实时分析在矫/解矫人员、人员画像、日常监管、"
            "月度考核、定位预警、请假外出及多表交叉统计，欢迎直接输入业务问题或点击下方推荐。"
            if is_oos
            else (
                "你好！我是广州社区矫正智能问数助手，已接入全市社区矫正实时只读业务库。"
                "支持任意自然语言多表统计、趋势分析、排名对比及个人定位与监管记录查询，欢迎直接提问或点击下方推荐。"
            )
        )
        card = ResultCardPayload(
            title="广州社区矫正智能问数助手",
            scope_note="面向广州市社区矫正只读业务数据，支持自由自然语言问数、多表关联分析与可视化报告输出。",
            summary=summary,
            meta=["广州市司法局", "智能问数助手", "实时只读库"],
            data_status="live",
            blocks=[],
            suggestions=[
                "统计各区当前在矫人数及重点管理人数排名",
                "统计历史上已期满解矫、终止或移出的人数按结束类型分布",
                "查询外出请假时长最长的前 10 条请假记录",
            ],
        )
        return {"card": card, "summary": card.summary}

    def _node_clarify(self, state: AgentState) -> dict[str, Any]:
        plan: IntentPlan = state["intent_plan"]
        ask = plan.clarification_question or "请补充您想查询的具体业务主题、对象、区县或时间范围，例如“天河区本月在矫人数”或“各区定位异常统计”。"
        card = ResultCardPayload(
            title="请补充查询条件",
            scope_note="当前提问信息较简略，明确对象、区划或业务维度后即可为您生成精确统计分析。",
            summary=ask,
            meta=["广州市司法局", "意图澄清", "智能问数助手"],
            data_status="live",
            notice=ask,
            blocks=[],
            suggestions=[
                "本月在矫概况和各区在矫排名",
                "按罪名统计当前在矫人数排名前 10 名",
                "统计各区在矫人数、累计实地走访次数与心理测评份数对比",
            ],
        )
        return {"card": card, "summary": card.summary}

    def _node_missing_source(self, state: AgentState) -> dict[str, Any]:
        plan: IntentPlan = state["intent_plan"]
        reason = plan.missing_source_reason or "当前业务库尚未接入该专题所需源数据，等待产品确认数据源同步后自动开放实时统计。"
        card = ResultCardPayload(
            title=f"{state['question'][:28]}（待接入数据源）",
            scope_note="经核实当前业务库数据覆盖范围，该专题相关源数据尚未同步，系统坚持零编造原则如实反馈。",
            summary=reason,
            meta=[
                (plan.entities.org_names[0] if plan.entities.org_names else "广州市司法局"),
                plan.time_range.label,
                "待接入数据源",
            ],
            data_status="pending_source",
            notice=reason,
            blocks=[],
            suggestions=[
                "本月在矫概况和各区在矫排名",
                "统计主档已标注风险等级的人员分布",
                "本月危险性评估指标：文化程度的数量和占比",
            ],
        )
        return {"card": card, "summary": card.summary}

    def _node_indicator(self, state: AgentState) -> dict[str, Any]:
        plan: IntentPlan = state["intent_plan"]
        self._emit_stage("executing_sql", "正在查询危险性评估三级指标实时分布...")
        filters = QueryFilters(
            org_name=plan.entities.org_names[0] if plan.entities.org_names else None,
            start_date=plan.time_range.start_date,
            end_date=plan.time_range.end_date,
            time_label=plan.time_range.label,
            indicator_code=plan.indicator_code or "ind_02",
        )
        traces = list(state.get("traces", []))
        card, ind_traces = self.themes.execute_theme("indicator", state["question"], filters)
        executed_sql = ""
        executed_tables: list[str] = []
        for tr in ind_traces:
            traces = self._record_trace(traces, tr)
            if tr.detail.get("sql"):
                executed_sql = str(tr.detail["sql"])
            for t in tr.detail.get("tables") or []:
                if t not in executed_tables:
                    executed_tables.append(str(t))

        # Backfill indicator items into state["rows"] and state["sql"] for unified telemetry & evaluation
        ind_rows: list[dict[str, Any]] = []
        for blk in card.blocks:
            if blk.get("type") == "indicator_selector":
                for it in blk.get("items") or []:
                    ind_rows.append(
                        {
                            "分类": it.get("name"),
                            "人数": it.get("value"),
                            "占比": it.get("percent"),
                        }
                    )

        return {
            "card": card,
            "summary": card.summary,
            "sql": executed_sql,
            "rows": ind_rows,
            "columns": ["分类", "人数", "占比"] if ind_rows else [],
            "retrieved_tables": executed_tables,
            "traces": traces,
        }

    # ------------------------------------------------------------------
    # Stage 2: 0ms Deterministic Schema Link & BFS Bridge Expansion (tables merged into Stage 1!)
    # ------------------------------------------------------------------
    def _node_schema_link(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._emit_stage("retrieving", "正在推导关联路径并校验白名单表集合...")

        plan: IntentPlan = state["intent_plan"]
        rewritten = state.get("rewritten_question") or state["question"]

        # Single local lexical/term recall (reused by Stage 3 — zero duplicate retrieve() calls!)
        lex_ret = self.retriever.retrieve(
            question=rewritten,
            dialect=self.settings.db_dialect,
            top_k=10,
        )
        term_names = [t.get("term", "") for t in lex_ret.matched_terms if t.get("term")]

        # Consume tables already selected by Stage 1 merged fast-LLM call (0ms extra LLM round-trip!)
        chosen_tables = [t for t in (plan.tables or []) if t in self.catalog.table_map]
        retrieval_mode = "merged_fast_llm_directory_40" if chosen_tables else lex_ret.retrieval_mode
        if not chosen_tables:
            chosen_tables = list(lex_ret.tables[:8])

        # Ensure explicit whitelisted tables mentioned in question are preserved
        for m in _TABLE_LITERAL_RE.finditer(state["question"]):
            t = m.group(0)
            if t in self.catalog.table_map and t not in chosen_tables:
                chosen_tables.insert(0, t)

        # Ensure person/org/dict lookup tables are present when entities require them
        if (plan.entities.person_names or plan.entities.person_codes) and "t_sj_prisonerinfo" not in chosen_tables:
            chosen_tables.insert(0, "t_sj_prisonerinfo")
        if plan.entities.org_names and "t_sfdn_prisonerinfo" not in chosen_tables:
            chosen_tables.append("t_sfdn_prisonerinfo")
        if plan.entities.dict_keywords and "t_sj_terminal_dict" not in chosen_tables:
            chosen_tables.append("t_sj_terminal_dict")

        # BFS shortest-path bridge table auto-expansion + 1:N anti-fanout warnings
        expanded_tables, join_paths = self.catalog.find_join_paths(chosen_tables[:10])
        dur = int((time.perf_counter() - t0) * 1000)

        tr = TraceItem(
            step="retrieve_semantic",
            title="白名单表校验与关联路径推导",
            status="done",
            duration_ms=dur,
            detail={
                "tables": expanded_tables,
                "table_scores": {t: lex_ret.table_scores.get(t, 1.0) for t in expanded_tables},
                "terms": term_names,
                "join_paths": join_paths,
                "retrieval_mode": retrieval_mode,
                "complexity": plan.complexity,
            },
        )
        return {
            "retrieved_tables": expanded_tables,
            "table_scores": lex_ret.table_scores,
            "join_paths": join_paths,
            "matched_terms": term_names,
            "matched_terms_objs": lex_ret.matched_terms,
            "matched_dicts": lex_ret.matched_dicts,
            "retrieval_mode": retrieval_mode,
            "traces": self._record_trace(state.get("traces", []), tr),
        }

    # ------------------------------------------------------------------
    # Stage 3: Runtime Value Linking + Dynamic Top-5 Few-Shot + Enhanced M-Schema
    # ------------------------------------------------------------------
    def _node_value_link_and_fewshot(self, state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        self._emit_stage("retrieving", "正在探查真实库值与召回黄金 Few-Shot 示例...")

        plan: IntentPlan = state["intent_plan"]
        rewritten = state.get("rewritten_question") or state["question"]
        tables = state.get("retrieved_tables") or ["t_sj_prisonerinfo"]
        join_paths = state.get("join_paths") or []

        vl = self.value_linker.probe(
            person_names=plan.entities.person_names,
            person_codes=plan.entities.person_codes,
            org_names=plan.entities.org_names,
            dict_keywords=plan.entities.dict_keywords,
            selected_tables=tables,
            original_question=state["question"],
        )

        # Dynamic Top-5 golden Few-Shot recall
        examples = self.retriever.rank_examples(
            question=rewritten,
            selected_tables=tables,
            dialect=self.settings.db_dialect,
            limit=5,
        )
        fewshot_titles = [str(ex.get("question", ""))[:48] for ex in examples if ex.get("question")]

        # Reuse cached matched terms & dicts from Stage 2 (no duplicate retriever.retrieve()!)
        m_schema = self.catalog.build_m_schema(
            table_names=tables,
            matched_terms=state.get("matched_terms_objs") or [],
            matched_dicts=state.get("matched_dicts") or [],
            dialect=self.settings.db_dialect,
            max_chars=12500,
            join_path_hints=join_paths,
            probed_values=vl.to_trace_list(),
        )

        dur = int((time.perf_counter() - t0) * 1000)
        tr = TraceItem(
            step="value_link",
            title="实时库值探查与黄金示例召回",
            status="done",
            duration_ms=dur,
            detail={
                "probed_values": vl.to_trace_list(),
                "fewshot_titles": fewshot_titles,
                "join_paths": join_paths,
                "example_count": len(examples),
            },
        )
        return {
            "value_link": vl,
            "examples": examples,
            "m_schema": m_schema,
            "traces": self._record_trace(state.get("traces", []), tr),
        }

    def _route_after_value_link(self, state: AgentState) -> str:
        vl: ValueLinkResult = state["value_link"]
        if vl.person_status == "ambiguous":
            return "disambiguation"
        if vl.person_status == "not_found":
            return "not_found"
        if not self.settings.llm_configured:
            return "offline"
        plan: IntentPlan = state["intent_plan"]
        if plan.complexity == "complex" and self.settings.enable_dual_candidate_sql:
            return "dual"
        return "single"

    def _node_render_disambiguation(self, state: AgentState) -> dict[str, Any]:
        vl: ValueLinkResult = state["value_link"]
        plan: IntentPlan = state["intent_plan"]
        target = vl.person_target or ""
        opts = vl.disambiguation_options
        mask_note = "（姓名与编号已脱敏展示）" if self.settings.mask_pii else ""
        card = ResultCardPayload(
            title=f"检索到 {len(opts)} 位匹配「{target}」的矫正对象",
            scope_note=f"存在重名或多位相似记录，请点击下方具体编号继续执行您的原问题查询{mask_note}。",
            summary=f"共匹配到 {len(opts)} 位候选矫正对象，请选择具体对象以精准查询相关记录。",
            meta=["重名消歧", plan.time_range.label, "矫正对象档案"],
            data_status="live",
            notice="检测到多位重名对象，请点击下方对应人员继续查询。",
            disambiguation_options=opts,
            blocks=[],
            suggestions=[o.prompt for o in opts[:3]],
        )
        return {"card": card, "summary": card.summary}

    def _node_render_not_found(self, state: AgentState) -> dict[str, Any]:
        vl: ValueLinkResult = state["value_link"]
        plan: IntentPlan = state["intent_plan"]
        target = vl.person_target or ""
        card = ResultCardPayload(
            title=f"未检索到矫正对象「{target}」",
            scope_note="已按姓名与社区矫正人员编号在矫正对象档案中完成检索，未匹配到对应记录；为防止误导，绝不回退全市汇总。",
            summary=f"未在业务库中找到与「{target}」匹配的社区矫正对象，请核对姓名或输入完整社区矫正人员编号重试。",
            meta=["个人档案检索", plan.time_range.label, "矫正对象档案"],
            data_status="live",
            notice=f"查无此人：未检索到「{target}」的矫正档案记录。",
            blocks=[],
            suggestions=["本月在矫概况和各区在矫排名", "本月定位预警概况和各区定位明细"],
        )
        return {"card": card, "summary": card.summary}

    def _node_render_offline_fallback(self, state: AgentState) -> dict[str, Any]:
        """Graceful no-LLM fallback showing recalled tables & business terms."""
        q = state["question"]
        plan: IntentPlan = state["intent_plan"]
        tables = state.get("retrieved_tables") or []
        terms = state.get("matched_terms") or []
        scores = state.get("table_scores") or {}

        tr = TraceItem(
            step="generate_sql",
            title="智能 SQL 生成（未配置 LLM）",
            status="skipped",
            detail={"reasoning": "当前 .env 尚未配置有效 LLM_API_KEY，跳过 SQL 生成并展示语义选表透视结果。"},
        )
        traces = self._record_trace(state.get("traces", []), tr)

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
            scope_note="当前环境尚未配置 LLM API Key，已展示 40 表语义层召回结果；配置大模型密钥后即可自动生成并执行实时分析。",
            summary=(
                f"已为问题「{q}」召回 {len(tables)} 张候选白名单表"
                f"（首选：{', '.join(tables[:3]) or '无'}），命中业务术语：{', '.join(terms) or '无'}。"
                "配置 `.env` 中的 LLM_API_KEY 后即可开启完整 V2 智能问数。"
            ),
            meta=[
                (plan.entities.org_names[0] if plan.entities.org_names else "广州市司法局"),
                plan.time_range.label,
                f"语义召回（{state.get('retrieval_mode', 'hybrid_lexical_tfidf')}）",
            ],
            data_status="partial",
            notice="当前尚未配置 LLM API Key，已展示选表与语义召回透视结果；配置 `.env` 后即可开启开放式 Text-to-SQL。",
            blocks=[
                {
                    "type": "table",
                    "title": "语义层候选表召回结果",
                    "columns": [
                        {"key": "table_name", "label": "白名单表名", "align": "left"},
                        {"key": "business_name", "label": "业务名称", "align": "left"},
                        {"key": "domain", "label": "所属域", "align": "center"},
                        {"key": "score", "label": "相关度", "align": "right"},
                    ],
                    "rows": table_rows,
                }
            ],
            suggestions=["本月在矫概况和各区在矫排名", "本月危险性评估指标：文化程度的数量和占比"],
        )
        return {"card": card, "summary": card.summary, "traces": traces}

    # ------------------------------------------------------------------
    # Stage 4A: Simple Path -> Single Deep Reasoning SQL + Repair + Semantic Critic
    # ------------------------------------------------------------------
    def _node_single_generate_and_critic(self, state: AgentState) -> dict[str, Any]:
        traces = list(state.get("traces", []))
        self._emit_stage("generating_sql", "正在调用深度思考模型生成只读 SQL...")

        run = self._execute_candidate_pipeline(
            label="单路深度方案",
            strategy="标准只读聚合与关联策略",
            strategy_instruction="",
            state=state,
            max_repairs=2,
            traces=traces,
            emit_steps=True,
        )

        # Lightweight Semantic Critic on 0-row results (check for over-filtering / wrong is_del / missed dict)
        if run.status == "ok" and run.row_count == 0 and self.db.settings.db_configured:
            self._emit_stage("validating_sql", "查询返回 0 行，正在触发语义审校自检...")
            critic_run = self._run_semantic_critic(run, state)
            if critic_run is not None:
                traces = self._record_trace(
                    traces,
                    TraceItem(
                        step="repair_sql",
                        title="0 行语义审校自动修正",
                        status="repaired",
                        duration_ms=critic_run.duration_ms,
                        detail={
                            "sql": critic_run.sql,
                            "reasoning": "语义审校发现原 SQL 存在过度过滤或口径偏差，已定向修正并重新执行。",
                            "reasoning_content": critic_run.reasoning_content[:1600],
                            "row_count": critic_run.row_count,
                        },
                    ),
                )
                run = critic_run
            else:
                traces = self._record_trace(
                    traces,
                    TraceItem(
                        step="semantic_critic",
                        title="0 行语义审校确认",
                        status="done",
                        detail={"reasoning": "经审校确认原 SQL 口径准确，当前业务条件下确实无匹配记录（0 行）。"},
                    ),
                )

        return {
            "sql": run.sql,
            "reasoning_content": run.reasoning_content,
            "guard_checks": run.guard_checks,
            "rows": run.rows,
            "columns": run.columns,
            "report_meta": run.report_meta,
            "last_error": run.error if run.status == "error" else None,
            "traces": traces,
        }

    # ------------------------------------------------------------------
    # Stage 4B + Stage 5: Complex Path -> Parallel Dual Candidates + Judge
    # ------------------------------------------------------------------
    def _node_dual_generate_and_judge(self, state: AgentState) -> dict[str, Any]:
        traces = list(state.get("traces", []))
        self._emit_stage("generating_sql", "检测到复杂多表查询，正在并行生成 2 套差异化候选方案...")

        strategy_a = (
            "【方案 A 专项策略：CTE 分步预聚合防膨胀】\n"
            "请优先使用 WITH CTE 将每个 1:N 子表分别按矫正对象主键或区县预先聚合完毕，再与主档表 LEFT JOIN 合并计算，"
            "彻底杜绝多表直连产生的笛卡尔积重复计数或人数膨胀！"
        )
        strategy_b = (
            "【方案 B 专项策略：精准联表 / 窗口函数 / 子查询】\n"
            "请采用最清晰直观的 SQL 表达：分组 Top-N 或环比优先使用窗口函数（ROW_NUMBER() / LAG()），"
            "否定与差集条件优先使用 NOT EXISTS，确保逻辑严密、边界清晰。"
        )

        pool = ThreadPoolExecutor(max_workers=2)
        fut_a = pool.submit(
            self._execute_candidate_pipeline,
            "方案 A",
            "CTE 分步预聚合防膨胀策略",
            strategy_a,
            state,
            1,
            None,
            False,
        )
        fut_b = pool.submit(
            self._execute_candidate_pipeline,
            "方案 B",
            "联表/窗口/子查询策略",
            strategy_b,
            state,
            1,
            None,
            False,
        )
        branch_timeout = max(float(self.settings.llm_reasoning_timeout_sec) + 5.0, 20.0)
        done, _ = futures_wait([fut_a, fut_b], timeout=branch_timeout)

        def _collect(fut, lbl: str, strat: str) -> CandidateRun:
            if fut in done:
                try:
                    return fut.result(timeout=0)
                except Exception as exc:
                    return CandidateRun(label=lbl, strategy=strat, status="error", error=f"候选执行异常：{exc}")
            return CandidateRun(label=lbl, strategy=strat, status="error", error=f"候选执行超时（>{int(branch_timeout)}s）")

        cand_a = _collect(fut_a, "方案 A", "CTE 分步预聚合防膨胀策略")
        cand_b = _collect(fut_b, "方案 B", "联表/窗口/子查询策略")
        pool.shutdown(wait=False, cancel_futures=True)

        self._emit_stage("validating_sql", "正在对比双路候选 SQL 与真实执行结果择优...")
        t_judge = time.perf_counter()
        winner, judge_reason, judge_rc = self._judge_candidates(cand_a, cand_b, state)
        judge_ms = int((time.perf_counter() - t_judge) * 1000)

        # If winning candidate still returned 0 rows, run one semantic critic check
        if winner.status == "ok" and winner.row_count == 0 and self.db.settings.db_configured:
            critic_run = self._run_semantic_critic(winner, state)
            if critic_run is not None and critic_run.row_count > 0:
                winner = critic_run
                judge_reason = f"{judge_reason}；随后 0 行语义审校修正返回 {critic_run.row_count} 行。"

        traces = self._record_trace(
            traces,
            TraceItem(
                step="judge_select",
                title=f"双路候选对比择优（采纳 {winner.label}）" if winner.status == "ok" else "双路候选均未通过校验",
                status="done" if winner.status == "ok" else "error",
                duration_ms=judge_ms + max(cand_a.duration_ms, cand_b.duration_ms),
                detail={
                    "complexity": "complex",
                    "candidates": [cand_a.to_trace_dict(), cand_b.to_trace_dict()],
                    "winner": winner.label if winner.status == "ok" else "",
                    "judge_reason": judge_reason,
                    "reasoning_content": (judge_rc or winner.reasoning_content)[:1800],
                    "sql": winner.sql,
                    "guard_checks": winner.guard_checks,
                    "row_count": winner.row_count,
                    "error": winner.error if winner.status == "error" else None,
                },
            ),
        )

        return {
            "sql": winner.sql,
            "reasoning_content": winner.reasoning_content,
            "guard_checks": winner.guard_checks,
            "rows": winner.rows,
            "columns": winner.columns,
            "report_meta": winner.report_meta,
            "last_error": winner.error if winner.status == "error" else None,
            "traces": traces,
        }

    def _execute_candidate_pipeline(
        self,
        label: str,
        strategy: str,
        strategy_instruction: str,
        state: AgentState,
        max_repairs: int,
        traces: list[TraceItem] | None,
        emit_steps: bool,
    ) -> CandidateRun:
        t_start = time.perf_counter()
        run = CandidateRun(label=label, strategy=strategy)

        prompt = self._build_sql_prompt(
            question=state.get("rewritten_question") or state["question"],
            m_schema=state.get("m_schema", ""),
            examples=state.get("examples", []),
            plan=state.get("intent_plan"),
            value_link=state.get("value_link"),
            strategy_instruction=strategy_instruction,
        )

        try:
            resp = self._call_reasoning_sql(prompt)
            sql, reasoning = extract_xml_sql(resp.content)
            run.sql = sql
            run.reasoning_content = resp.reasoning_content or reasoning
            run.report_meta = extract_xml_meta(resp.content)
            if emit_steps and traces is not None:
                traces.append(
                    TraceItem(
                        step="generate_sql",
                        title="生成候选只读 SQL",
                        status="done",
                        duration_ms=resp.latency_ms,
                        detail={
                            "sql": sql,
                            "reasoning": reasoning,
                            "reasoning_content": run.reasoning_content[:1800],
                            "complexity": "simple",
                        },
                    )
                )
                if getattr(self, "_trace_cb", None):
                    self._trace_cb(traces[-1])
        except Exception as exc:
            run.error = f"LLM SQL 生成失败：{exc}"
            run.duration_ms = int((time.perf_counter() - t_start) * 1000)
            return run

        for attempt in range(max_repairs + 1):
            if emit_steps:
                self._emit_stage("validating_sql", "正在执行 AST 只读安全护栏与白名单校验...")
            g: GuardResult = self.guard.validate_and_rewrite(
                raw_sql=run.sql,
                dialect=self.settings.db_dialect,
                org_context=state.get("org_context"),
            )
            if emit_steps and traces is not None:
                tr_val = TraceItem(
                    step="validate_sql",
                    title="AST 安全护栏校验",
                    status="done" if g.ok else "error",
                    detail={
                        "sql": g.sql,
                        "tables": g.tables_referenced,
                        "guard_checks": g.checks,
                        "error": g.error,
                    },
                )
                traces.append(tr_val)
                if getattr(self, "_trace_cb", None):
                    self._trace_cb(tr_val)

            if not g.ok:
                run.error = g.error
                if attempt < max_repairs:
                    repaired = self._repair_candidate_sql(run.sql, g.error or "", g.hints, state, attempt + 1, traces, emit_steps)
                    if repaired:
                        run.sql = repaired
                        continue
                break

            run.sql = g.sql
            run.guard_checks = g.checks
            run.tables_referenced = g.tables_referenced

            if not self.db.settings.db_configured:
                run.error = "业务数据库未配置（请在项目根目录 .env 中配置只读数据库参数）"
                break

            if emit_steps:
                self._emit_stage("executing_sql", "正在只读执行查询...")
            try:
                exec_res = self.db.execute_readonly(run.sql)
                run.status = "ok"
                run.columns = exec_res.columns
                run.rows = exec_res.rows
                run.row_count = exec_res.row_count
                run.error = None
                if emit_steps and traces is not None:
                    tr_ex = TraceItem(
                        step="execute_sql",
                        title="执行只读 SQL 查询",
                        status="done",
                        duration_ms=exec_res.duration_ms,
                        detail={"sql": run.sql, "row_count": exec_res.row_count},
                    )
                    traces.append(tr_ex)
                    if getattr(self, "_trace_cb", None):
                        self._trace_cb(tr_ex)
                break
            except Exception as exc:
                run.error = str(exc)
                if emit_steps and traces is not None:
                    tr_err = TraceItem(
                        step="execute_sql",
                        title="SQL 执行报错（准备自修复）",
                        status="error",
                        detail={"sql": run.sql, "error": run.error},
                    )
                    traces.append(tr_err)
                    if getattr(self, "_trace_cb", None):
                        self._trace_cb(tr_err)
                if attempt < max_repairs:
                    repaired = self._repair_candidate_sql(run.sql, run.error, [], state, attempt + 1, traces, emit_steps)
                    if repaired:
                        run.sql = repaired
                        continue
                break

        run.duration_ms = int((time.perf_counter() - t_start) * 1000)
        return run

    def _repair_candidate_sql(
        self,
        bad_sql: str,
        error_msg: str,
        hints: list[str],
        state: AgentState,
        attempt: int,
        traces: list[TraceItem] | None,
        emit_steps: bool,
    ) -> str | None:
        if emit_steps:
            self._emit_stage("repairing_sql", f"正在进行第 {attempt} 轮 SQL 自动修复...")
        hint_block = "\n".join(f"- {h}" for h in hints)
        repair_prompt = (
            f"你之前生成的 {self.settings.db_dialect} 只读 SQL 未通过安全护栏或数据库执行失败。\n"
            f"【用户问题】{state.get('rewritten_question') or state['question']}\n"
            f"【原 SQL】\n{bad_sql}\n"
            f"【报错信息】\n{error_msg}\n"
            f"{'【修复建议】\n' + hint_block if hint_block else ''}\n"
            f"【参考 M-Schema】\n{state.get('m_schema', '')}\n\n"
            "请严格遵守表名大小写、软删除列名、禁止无 time 条件扫 t_sj_localinfo、仅单条只读 SELECT 的规则；"
            "所有 SELECT 输出列必须使用简洁中文业务别名，英文枚举码值须用 CASE WHEN 转为中文。\n"
            "按以下 XML 格式返回修复后的 SQL：\n"
            "<reasoning>简要说明修复原因</reasoning>\n<sql>修复后的单条 SELECT SQL</sql>"
        )
        try:
            resp = self._call_reasoning_sql(repair_prompt)
            fixed_sql, reasoning = extract_xml_sql(resp.content)
            if emit_steps and traces is not None:
                tr_rep = TraceItem(
                    step="repair_sql",
                    title=f"第 {attempt} 轮 SQL 自动修复",
                    status="repaired",
                    duration_ms=resp.latency_ms,
                    detail={
                        "sql": fixed_sql,
                        "reasoning": reasoning,
                        "reasoning_content": resp.reasoning_content[:1600],
                        "error": error_msg,
                    },
                )
                traces.append(tr_rep)
                if getattr(self, "_trace_cb", None):
                    self._trace_cb(tr_rep)
            return fixed_sql
        except Exception:
            return None

    def _run_semantic_critic(self, run: CandidateRun, state: AgentState) -> CandidateRun | None:
        """One-round Critic when SQL returns 0 rows: checks for over-filtering, wrong is_del, or dict mismatch."""
        plan: IntentPlan | None = state.get("intent_plan")
        vl: ValueLinkResult | None = state.get("value_link")

        # V2.2 lightweight pre-check: skip slow LLM critic when 0 rows is obviously caused by an explicit out-of-range
        # year (e.g. <=2023 or >=2028) or an explicit org name that probed 0 matches in the live DB (e.g. 火星司法所).
        if plan and plan.time_range.explicit and plan.time_range.start_date:
            m_yr = re.match(r"^(\d{4})", plan.time_range.start_date)
            if m_yr and (int(m_yr.group(1)) <= 2023 or int(m_yr.group(1)) >= 2028):
                return None
        if plan and plan.entities.org_names and vl is not None:
            org_probes = [it for it in vl.probed_values if it.category == "org"]
            if org_probes and all(not it.matched for it in org_probes):
                return None

        time_explicit = bool(plan and plan.time_range.explicit)
        critic_prompt = (
            "你执行的只读 SQL 语法正确但返回了 **0 行**。请审校是否存在以下常见口径错误：\n"
            "1. 统计已解矫/移出/终止人员时误加了 `is_del = 0`（应为 `is_del = 1`）；\n"
            "2. 用户未指定明确时间段（time_explicit="
            f"{time_explicit}）却误加了过窄的当月时间过滤；\n"
            "3. 对含中文单位的 `t_sj_leave_record.duration` 误加了纯数字 REGEXP 过滤（应用 TIMESTAMPDIFF）；\n"
            "4. 对 `t_sj_leave_record.leave_type` 或 `t_sj_leave_record.type` 与 `t_sj_terminal_dict` 做了 `INNER JOIN`（`leave_type` 本身已存中文，严禁 INNER JOIN 字典表，请改用 `LEFT JOIN` + `COALESCE(d.name, NULLIF(lr.leave_type, ''), '未分类')`）；\n"
            "5. 对罪名/文化程度/机构名用了过严的等值匹配而未参考【Probed Live DB Values】；\n"
            "6. 若经检查 SQL 口径完全正确、该条件下确实无数据（例如 2025 年某冷门过滤或某人近 3 天确实无记录），请保持原判，切勿放宽用户的显式过滤条件！\n\n"
            f"【用户问题】{state.get('rewritten_question') or state['question']}\n"
            f"【已执行 SQL】\n{run.sql}\n"
            f"【参考 M-Schema 与实时探查库值】\n{state.get('m_schema', '')}\n\n"
            "若确认 0 行属实请输出：<verdict>KEEP</verdict><reasoning>原因</reasoning>\n"
            "若确认有口径错误并可修正请输出：<verdict>REVISE</verdict><reasoning>修正点</reasoning><sql>修正后的单条只读 SQL</sql>"
        )
        try:
            resp = self._call_reasoning_sql(critic_prompt, max_tokens=2048)
            m_verdict = _VERDICT_XML_RE.search(resp.content)
            verdict = m_verdict.group(1).strip().upper() if m_verdict else "KEEP"
            if verdict != "REVISE":
                return None
            fixed_sql, _ = extract_xml_sql(resp.content)
            if not fixed_sql or fixed_sql.strip() == run.sql.strip():
                return None
            g = self.guard.validate_and_rewrite(
                raw_sql=fixed_sql,
                dialect=self.settings.db_dialect,
                org_context=state.get("org_context"),
            )
            if not g.ok:
                return None
            exec_res = self.db.execute_readonly(g.sql)
            if exec_res.row_count == 0:
                return None
            return CandidateRun(
                label=run.label,
                strategy=run.strategy,
                sql=g.sql,
                status="ok",
                columns=exec_res.columns,
                rows=exec_res.rows,
                row_count=exec_res.row_count,
                duration_ms=resp.latency_ms + exec_res.duration_ms,
                reasoning_content=resp.reasoning_content,
                guard_checks=g.checks,
                tables_referenced=g.tables_referenced,
                report_meta=run.report_meta,
            )
        except Exception:
            return None

    def _judge_candidates(
        self,
        cand_a: CandidateRun,
        cand_b: CandidateRun,
        state: AgentState,
    ) -> tuple[CandidateRun, str, str]:
        """Execution-guided Judge selecting the superior SQL candidate."""
        if cand_a.status == "ok" and cand_b.status != "ok":
            return cand_a, f"方案 A 执行成功（返回 {cand_a.row_count} 行），方案 B 未通过校验/执行，直接采纳方案 A。", ""
        if cand_b.status == "ok" and cand_a.status != "ok":
            return cand_b, f"方案 B 执行成功（返回 {cand_b.row_count} 行），方案 A 未通过校验/执行，直接采纳方案 B。", ""
        if cand_a.status != "ok" and cand_b.status != "ok":
            return cand_a, "两套候选方案均未通过安全护栏或数据库执行校验。", ""

        # Both succeeded -> fast equality check avoids an unnecessary Judge call!
        if cand_a.row_count == cand_b.row_count and _rows_signature(cand_a.rows) == _rows_signature(cand_b.rows):
            return (
                cand_a,
                f"两套候选方案执行结果完全一致（均返回 {cand_a.row_count} 行），免调用裁判直接采纳结构稳健的方案 A。",
                "",
            )

        # V2.2: Fast non-thinking JSON Judge (~0.8~1.2s) compares both SQLs + top 8 rows
        judge_prompt = (
            f"【用户问题】{state.get('rewritten_question') or state['question']}\n\n"
            f"【方案 A（{cand_a.strategy}，返回 {cand_a.row_count} 行）】\n```sql\n{cand_a.sql}\n```\n"
            f"前 8 行结果：{json.dumps(cand_a.rows[:8], ensure_ascii=False)}\n\n"
            f"【方案 B（{cand_b.strategy}，返回 {cand_b.row_count} 行）】\n```sql\n{cand_b.sql}\n```\n"
            f"前 8 行结果：{json.dumps(cand_b.rows[:8], ensure_ascii=False)}\n\n"
            "重点核查：\n"
            "1. 多表联查是否存在 1:N 直接 JOIN 导致的重复计数（例如某区在矫人数明显大于全市 87 人，或人数与子表记录数成倍膨胀）；\n"
            "2. 是否严格遵循用户的否定/窗口/时间/历史解矫（is_del=1）口径；\n"
            "3. 非空有合理数据的方案优于因过滤过严导致 0 行的方案。\n\n"
            '严格输出 JSON：{"winner": "A" 或 "B", "reason": "1~2句简洁中文择优理由"}'
        )
        try:
            raw, _ = self.llm.call_fast_json(_JUDGE_SYSTEM_PROMPT, judge_prompt, max_tokens=400)
            pick_raw = str(raw.get("winner") or "").strip().upper()
            pick = "A" if pick_raw.startswith("A") else ("B" if pick_raw.startswith("B") else ("A" if cand_a.row_count >= cand_b.row_count else "B"))
            reason = str(raw.get("reason") or "").strip() or f"综合语义准确度与结果合理性，采纳方案 {pick}。"
            chosen = cand_a if pick == "A" else cand_b
            return chosen, reason, ""
        except Exception:
            chosen = cand_a if cand_a.row_count >= cand_b.row_count else cand_b
            return chosen, f"裁判调用超时，按稳健策略采纳 {chosen.label}（返回 {chosen.row_count} 行）。", ""

    # ------------------------------------------------------------------
    # Stage 6: AI Business Report Synthesis
    # ------------------------------------------------------------------
    def _node_synthesize_report(self, state: AgentState) -> dict[str, Any]:
        self._emit_stage("rendering", "正在基于真实查询结果合成中文业务分析报告...")
        q = state["question"]
        plan: IntentPlan = state["intent_plan"]
        traces = list(state.get("traces", []))

        if state.get("last_error"):
            card = ResultCardPayload(
                title=f"查询未完成：{q[:36]}",
                scope_note="本次查询在安全护栏校验或只读执行阶段未通过，已停止执行以保障数据安全。",
                summary=f"未能完成查询「{q}」，原因：{state['last_error']}",
                meta=[
                    (plan.entities.org_names[0] if plan.entities.org_names else "广州市司法局"),
                    plan.time_range.label,
                    "智能问数引擎",
                ],
                data_status="partial",
                notice=f"查询受阻：{state['last_error']}",
                blocks=[],
                suggestions=["本月在矫概况和各区在矫排名", "本月定位预警概况和各区定位明细"],
            )
            return {"card": card, "summary": card.summary, "traces": traces}

        raw_rows = state.get("rows") or []
        columns = state.get("columns") or []
        _, localized_rows, col_labels = localize_query_result(columns, raw_rows, catalog=self.catalog)
        default_summary = build_text2sql_summary(columns, localized_rows, col_labels)

        scope_org = plan.entities.org_names[0] if plan.entities.org_names else "广州市司法局"
        vl: ValueLinkResult | None = state.get("value_link")
        if vl and vl.resolved_person:
            p = vl.resolved_person
            scope_org = f"{p.get('district_name') or '未归属区'} · {p.get('office_name') or '未归属司法所'}"

        meta = [scope_org, plan.time_range.label, "实时只读业务库"]
        t0 = time.perf_counter()
        synth = self.synthesizer.synthesize(
            question=q,
            rewritten_question=state.get("rewritten_question") or q,
            columns=columns,
            rows=localized_rows,
            col_labels=col_labels,
            scope_meta=meta,
            default_summary=default_summary,
            max_limit=self.settings.sql_max_limit,
            fast_meta=state.get("report_meta"),
        )
        dur = int((time.perf_counter() - t0) * 1000)

        card = assemble_report_card(
            synthesis=synth,
            columns=columns,
            localized_rows=localized_rows,
            col_labels=col_labels,
            meta=meta,
        )
        traces = self._record_trace(
            traces,
            TraceItem(
                step="synthesize_report",
                title="AI 业务报告合成与智能选图",
                status="done",
                duration_ms=dur,
                detail={
                    "chart_preference": synth.chart_preference,
                    "kpi_count": len(synth.kpi_highlights),
                    "row_count": len(localized_rows),
                    "used_llm": synth.used_llm,
                },
            ),
        )
        return {"card": card, "summary": card.summary, "traces": traces}

    # ------------------------------------------------------------------
    # SQL Generation Prompt & Reasoning Call Hook (Mock-Friendly)
    # ------------------------------------------------------------------
    def _build_sql_prompt(
        self,
        question: str,
        m_schema: str,
        examples: list[dict[str, Any]],
        plan: IntentPlan | None = None,
        value_link: ValueLinkResult | None = None,
        strategy_instruction: str = "",
    ) -> str:
        ex_parts: list[str] = []
        for idx, ex in enumerate(examples[:5], start=1):
            pat = f"（骨架：{ex['sql_pattern']}）" if ex.get("sql_pattern") else ""
            ex_parts.append(f"示例 {idx}：{ex.get('question', '')}{pat}\n```sql\n{ex.get('sql', '').strip()}\n```")
        examples_block = "\n\n".join(ex_parts) if ex_parts else "（无额外示例）"

        anchor_date = self.themes.get_data_as_of()
        ctx_lines = [
            f"- 当前数据基准日期（今天）：{anchor_date}（计算相对日期如“近3天/昨天/本月”请严格以此日期为基准，勿用系统时钟 CURDATE()）"
        ]
        if plan is not None:
            if plan.time_range.explicit:
                if plan.time_range.is_all_time:
                    ctx_lines.append("- 时间范围：历史全量累计（不要加本月/近期时间截断条件！）")
                elif plan.time_range.start_date and plan.time_range.end_date:
                    ctx_lines.append(
                        f"- 显式时间区间：{plan.time_range.start_date} 至 {plan.time_range.end_date}（请严格按此区间过滤）"
                    )
            else:
                ctx_lines.append("- 时间范围：用户未指定具体起止日期，请勿强行加当月时间截断，避免把历史有效记录滤空！")
            if plan.entities.org_names:
                ctx_lines.append(f"- 区县/机构范围：{', '.join(plan.entities.org_names)}")
            if value_link and value_link.resolved_person:
                p = value_link.resolved_person
                ctx_lines.append(
                    f"- 已精确锁定矫正对象：t_sj_prisonerinfo.id = {p.get('id')}（SQJZRYBH='{p.get('SQJZRYBH')}', real_name='{p.get('real_name')}'），请直接按主键 id 关联过滤！"
                )
            elif plan.entities.person_names:
                ctx_lines.append(f"- 对象姓名：{', '.join(plan.entities.person_names)}")
        ctx_block = "\n".join(ctx_lines)

        return (
            f"你是广州社区矫正智能问数 SQL 专家，目标数据库方言为 `{self.settings.db_dialect}`。\n"
            "请严格遵守以下规则：\n"
            "1. 仅输出单条只读 SELECT / WITH...SELECT 语句，严禁 DML/DDL 或系统元数据查询。\n"
            "2. 所有表名必须严格按 M-Schema 中的原始大小写书写（lower_case_table_names=0）。\n"
            "3. 严格遵守各表软删除列名规范（如 `delete`=0、id_delete=0、isDel=0、is_del=0、del=0、deleted=0）；统计历史已解矫/移出/终止必须用 is_del=1。\n"
            "4. 查定位异常首选 t_sj_localinfo_check；若必须查 t_sj_localinfo，WHERE 中必须包含 time 时间区间条件。\n"
            "5. 多表联查严防 1:N 笛卡尔积重复计数：同时聚合主表人数与多个 N:1 子表时，必须先在独立 CTE 中各自按外键预聚合后再 LEFT JOIN 主表！\n"
            + (
                "6. 禁止输出真实姓名/身份证号/手机号等明文 PII 字段，统计聚合优先。\n"
                if self.settings.mask_pii
                else "6. 当前处于测试环境（MASK_PII=false），允许按需展示对象姓名与社区矫正人员编号。\n"
            )
            + "7. 所有 SELECT 输出列必须使用简洁易懂的中文业务别名（如 AS 区县、AS 司法所、AS 管理级别、AS 人数、AS 申请次数、AS 月份、AS 结束类型、AS 请假时长_小时），严禁输出英文字段名或 cnt/total_cnt 等英文缩写。\n"
            + "8. 所有英文枚举码值（如 NORMAL_EXPIRE/TRANSFER/TERMINATE/SUSPEND/APPROVED/CITY_IN 等）必须在 SQL 中用 CASE WHEN 翻译为中文业务名称。\n"
            + "9. 凡提问提及“考核月/月度考核/最新考核月”的定位次数、实地走访、当面报告、心理测试、学习时长或社区服务时长等指标汇总，必须优先使用月度考核汇总表 t_sj_prisonerinfo_detail（过滤 JSON_VALID(json)=1 并直接提取其 json 中的 28 项考核键如 $.locationRecord / $.visit / $.faceReport / $.psychologicalTest），避免多张原始明细表直连导致口径不一致。\n"
            + (f"\n{strategy_instruction}\n" if strategy_instruction else "")
            + f"\n{m_schema}\n\n"
            + f"【参考黄金 Few-Shot 示例】\n{examples_block}\n\n"
            + f"【当前数据基准日期与已解析条件】\n{ctx_block}\n\n"
            + f"【用户问题】\n{question}\n\n"
            + "请严格按以下 XML 格式输出：\n"
            + "<reasoning>简要自检表名、软删除列、防膨胀策略、中文别名与过滤口径</reasoning>\n"
            + "<sql>单条只读 SQL</sql>\n"
            + '<meta>{"title":"<=22字中文报告标题","scope":"1句纯中文业务口径（严禁表名/SQL）","chart":"horizontal_bar|bar|grouped_bar|line|donut|pie|none","suggestions":["追问1","追问2","追问3"]}</meta>'
        )

    def _call_reasoning_sql(self, prompt: str, max_tokens: int = 4096) -> ReasoningResponse:
        """Indirection hook supporting both real LLMRouterClient and test mocks."""
        if hasattr(self, "_call_llm_override") and self._call_llm_override is not None:
            raw = self._call_llm_override(prompt)
            return ReasoningResponse(content=raw, reasoning_content="", latency_ms=1)
        return self.llm.call_reasoning(
            system="你是严谨的司法行政社区矫正只读 SQL 专家，严禁编造字段名或违反只读护栏。",
            user=prompt,
            max_tokens=max_tokens,
        )

    def _call_llm(self, prompt: str) -> str:
        """Legacy helper kept for unit test monkey-patching compatibility."""
        return self.llm.call_reasoning(
            system="你是严谨的司法行政社区矫正只读 SQL 专家。",
            user=prompt,
        ).content
