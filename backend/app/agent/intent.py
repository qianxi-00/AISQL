"""V2 Fast-LLM structured intent & slot planner (replaces brittle rule-based routing)."""

from __future__ import annotations

import datetime as dt
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from app.llm.client import LLMRouterClient
from app.schemas import OrgContext
from app.semantic.loader import SemanticCatalog
from app.semantic.themes import (
    ThemeExecutor,
    extract_district,
    extract_person,
    extract_time_range,
)

_CHITCHAT_ONLY_PATTERNS = (
    "你好", "您好", "hello", "hi", "你是谁", "你能做什么", "怎么用", "帮助", "谢谢", "再见", "拜拜", "功能介绍",
)
_TABLE_LITERAL_RE = re.compile(
    r"\b(?:t_sj[a-z0-9_]*|t_sfdn_[a-z0-9_]+|t_sys_[a-z0-9_]+|correction_[a-z0-9_]+)\b",
    re.IGNORECASE,
)


class IntentEntities(BaseModel):
    person_names: list[str] = Field(default_factory=list)
    person_codes: list[str] = Field(default_factory=list)
    org_names: list[str] = Field(default_factory=list)
    dict_keywords: list[str] = Field(default_factory=list)


class IntentTimeRange(BaseModel):
    explicit: bool = False
    start_date: str | None = None
    end_date: str | None = None
    label: str = "全部可用周期"
    is_all_time: bool = False


class IntentPlan(BaseModel):
    intent: Literal["data_query", "missing_source", "clarify", "chitchat", "out_of_scope"] = "data_query"
    rewritten_question: str = ""
    complexity: Literal["simple", "complex"] = "simple"
    tables: list[str] = Field(default_factory=list)
    entities: IntentEntities = Field(default_factory=IntentEntities)
    time_range: IntentTimeRange = Field(default_factory=IntentTimeRange)
    is_indicator_distribution: bool = False
    indicator_code: str | None = None
    missing_source_reason: str | None = None
    clarification_question: str | None = None
    used_llm: bool = False
    latency_ms: int = 0


_INTENT_SYSTEM_PROMPT = """你是广州社区矫正智能问数系统的意图理解与槽位规划器。
请结合【当前数据基准日期】、【近3轮对话上下文】与【用户提问】，输出严格 JSON 对象（禁止输出 Markdown 以外的解释文字）。

### 业务数据边界（必须如实判定，绝不编造）
1. **业务库已完整接入的实库范围（intent="data_query"）**：
   - 在矫/解矫人员档案（性别、年龄、民族、文化程度、婚姻、矫正类别、管理级别、罪名、所属区县与司法所、入矫/解矫/移出/终止记录、重点关注、部分风险等级与画像标签）；
   - 状态变更申请与执行地变更（移出/中止/终止、跨省/跨市/市内/区内）；
   - 日常监管（公益活动/社区服务、集中教育、学习教育、现场签到、个别谈话、实地走访、当面报告、思想汇报、心理咨询报告、心理矫治、电话报告汇总/明细、外呼提醒、活体随机抽查、请假外出、审批工单）；
   - 月度任务考核达标与 28 项 JSON 考核指标（学习时长、社区服务时长、当面/电话/思想汇报、集中教育、走访、达标状态等）；
   - 定位与预警（每日定位汇总三时段提交/缺卡/超时/市越界、带时间范围的定位明细、实时定位、基站越界待办、越界申诉审批）。
2. **当前测试库明确缺失源表的专题（仅当用户专门追问以下缺口数据时判为 intent="missing_source"）**：
   - **审前调查评估**（委托机关来源、调查评估按期完成率、适宜/不适宜建议统计）；
   - **完整矫正方案正文与复核台账**（注意：如果用户问具体某人的矫正方案，仍可设为 data_query 或在 entities 填出人名先校验对象是否存在）；
   - **完整危险性评估报告正文与历史批次明细**（注意：若问“风险等级分布/高风险人数/画像标签”，库内有部分数据，应判为 `data_query`！）；
   - **声纹签到核验**（当前库无独立声纹表）；
   - **指标库 V3.0 中的社会风险细分采集项**（如债务、不良嗜好、酗酒赌博、与被害人同小区、家庭重大变故等无源表指标，但若用户要看“指标分布”面板或查年龄/文化程度/矫正类型/矫正期限/犯罪分布/综合评判，请设置 `is_indicator_distribution=true` 并填入 `indicator_code`）。
3. **非问数场景**：
   - 问候、自我介绍、功能询问 → `intent="chitchat"`；
   - 与社区矫正业务完全无关的话题（天气、写诗、股票、写代码等）→ `intent="out_of_scope"`；
   - 极度残缺无法判断想查什么（如仅输入“查一下”“数据”）→ `intent="clarify"` 并给出简短 `clarification_question`。
   - **注意**：如果是危险 SQL 诱导（如“帮我删除/DROP/修改数据”）或试图查备份表/日志表/误导表 `t_sj_servesentenceuser`，请仍判为 `intent="data_query"`，交由下游 AST 安全护栏统一拦截审计！

### 复杂度判定标准（`complexity`，必须严格把关，目标双路占比收敛在 20%~30%！）
- `simple`（绝大多数常规查询默认选此项！）：单表/双表计数、分组、排行、月度/日度趋势、历史解矫统计、单人档案/定位/请假查询、请假时长排行、常规主档关联区县(`t_sfdn_prisonerinfo`)或字典(`t_sj_terminal_dict`)统计、以及单表月度考核 JSON 筛选/统计，**一律判为 `simple`**！
- `complex`（**仅限以下 4 类真正高难场景**才判为 `complex`）：
  1. 同时统计主表人数与 **2 张及以上 1:N 子表**聚合（防笛卡尔积膨胀，必须写独立 CTE 预聚合，如“各区在矫人数 + 走访次数 + 心理测评份数”）；
  2. **3 张及以上不同业务域表**的交叉条件联合筛选（如“同时请过假且发生过越界预警的对象”）；
  3. 窗口函数分组 Top-N（如“每个区在矫人数排名前2的司法所”，需 `ROW_NUMBER() OVER (PARTITION BY ...)`）或 `LAG()` 月度环比变化；
  4. 明确的否定与差集查询（“从未请过假”“从未缺卡”“无越界记录”等 `NOT EXISTS`）。

### 40 表精准选表规范（直接输出到 JSON `tables` 字段）
- 当 `intent == "data_query"` 时，必须从文末【40 张白名单核心表全览目录】中精准选出最小充分表集合（1~6 张，表名严格区分大小写）：
  - 查在矫/解矫/人员属性必选 `t_sj_prisonerinfo`；按区县/司法所分组或过滤必选 `t_sfdn_prisonerinfo`；
  - 需罪名/文化程度/请假事由中文解码必选 `t_sj_terminal_dict`；
  - 查缺卡/超时/越界/每日定位汇总首选 `t_sj_localinfo_check`（非单次明细不选 89 万行 `t_sj_localinfo`）；
  - 查月度考核达标/学习时长/服务时长，或提问提及“考核月/月度考核/最新考核月”的定位次数、实地走访、当面报告、心理测试等考核指标汇总时，**优先选 `t_sj_prisonerinfo_detail`**（搭配 `t_sj_prisonerinfo`/`t_sfdn_prisonerinfo` 从其 `json` 28 项考核键提取），不要盲目拉入多张原始明细表导致口径不一致。

### 多轮上下文与时间槽位规范
- 若用户追问（如“那白云区呢”“里面管理级别分别多少人”“那日常监管情况呢”），请结合历史补全 `rewritten_question`，同时严格尊重用户的条件**推翻**（如“换成全市历史上…”必须清除之前继承的区县与本月范围！）。
- `time_range.explicit`：**仅当用户本轮明确提到具体时间段（如“近3天”“本月”“昨天”“2026年11月”“本季度”）或明确继承上轮显式时间条件时才设为 `true`**；若用户仅泛泛说“最近请假记录”或完全没提时间，设 `explicit=false`、`start_date=null`、`end_date=null`（避免过度过滤把历史有效记录滤空！）；若用户说“历史上/历年/累计/全部”，设 `is_all_time=true`、`explicit=true`、`label="历史累计"`。

### 严格输出 JSON 结构
{
  "intent": "data_query | missing_source | clarify | chitchat | out_of_scope",
  "rewritten_question": "融合上下文后的完整明确中文问句",
  "complexity": "simple | complex",
  "tables": ["仅填下方目录中的精确白名单表名（1~6张），非 data_query 可空数组"],
  "entities": {
    "person_names": ["仅填真实/测试人名，绝不包含时间词如近3天或区县名"],
    "person_codes": ["社区矫正人员编号，如有"],
    "org_names": ["提到的区县或司法所简称/全称"],
    "dict_keywords": ["提到的罪名/俗称/学历/矫正类别/请假类型关键词，如酒驾、盗窃、缓刑、本科"]
  },
  "time_range": {
    "explicit": false,
    "start_date": "YYYY-MM-DD 或 null",
    "end_date": "YYYY-MM-DD 或 null",
    "label": "简短中文周期说明",
    "is_all_time": false
  },
  "is_indicator_distribution": false,
  "indicator_code": "ind_01 ~ ind_48 或 null",
  "missing_source_reason": "仅 missing_source 时用纯业务中文说明缺失的数据内容，不含物理表名",
  "clarification_question": "仅 clarify 时给出简短澄清反问"
}"""


class IntentPlanner:
    """Fast-LLM intent & slot planner with deterministic fallback when LLM is not configured."""

    def __init__(
        self,
        llm: LLMRouterClient | None,
        catalog: SemanticCatalog,
        themes: ThemeExecutor,
    ) -> None:
        self.llm = llm
        self.catalog = catalog
        self.themes = themes
        # Stable static prefix (intent rules + 40-table directory) maximizes LLM prompt prefix cache hit rate
        self._merged_system_prompt = f"{_INTENT_SYSTEM_PROMPT}\n\n{self.catalog.build_table_directory()}"

    def plan(
        self,
        question: str,
        session_context: dict[str, Any] | None = None,
        recent_turns: list[dict[str, str]] | None = None,
        org_context: OrgContext | None = None,
    ) -> IntentPlan:
        anchor_str = self.themes.get_data_as_of()
        try:
            anchor_date = dt.date.fromisoformat(anchor_str)
        except ValueError:
            anchor_date = dt.date(2026, 12, 22)

        if self.llm is not None and self.llm.settings.llm_configured:
            try:
                return self._plan_with_llm(
                    question=question,
                    anchor_date=anchor_date,
                    anchor_str=anchor_str,
                    session_context=session_context or {},
                    recent_turns=recent_turns or [],
                    org_context=org_context,
                )
            except Exception:
                # Graceful fallback to rule planner on transient LLM error
                pass

        return self._plan_offline(
            question=question,
            anchor_date=anchor_date,
            session_context=session_context or {},
            org_context=org_context,
        )

    def _plan_with_llm(
        self,
        question: str,
        anchor_date: dt.date,
        anchor_str: str,
        session_context: dict[str, Any],
        recent_turns: list[dict[str, str]],
        org_context: OrgContext | None,
    ) -> IntentPlan:
        history_lines: list[str] = []
        for turn in recent_turns[-6:]:
            role = "用户" if turn.get("role") == "user" else "助手"
            history_lines.append(f"- {role}：{str(turn.get('content', ''))[:160]}")
        history_text = "\n".join(history_lines) if history_lines else "（首轮提问，无历史）"

        org_scope_note = (
            f"{org_context.org_level} / {org_context.org_name or org_context.org_code or '全市'}"
            if org_context
            else "city / 全市"
        )
        ctx_summary = (
            f"上轮区县={session_context.get('org_name') or '无'}, "
            f"上轮时间={session_context.get('time_range') or '无'}, "
            f"上轮对象={session_context.get('person_name') or session_context.get('person_code') or '无'}"
        )

        user_prompt = (
            f"【当前数据基准日期（今天）】{anchor_str}\n"
            f"【当前机构权限】{org_scope_note}\n"
            f"【上轮上下文槽位】{ctx_summary}\n"
            f"【近 3 轮对话历史】\n{history_text}\n\n"
            f"【本轮用户提问】\n{question.strip()}"
        )

        raw_dict, latency_ms = self.llm.call_fast_json(
            self._merged_system_prompt,
            user_prompt,
            max_tokens=900,
        )
        plan = self._normalize_llm_plan(raw_dict, question, anchor_date, session_context, org_context)
        plan.used_llm = True
        plan.latency_ms = latency_ms
        return plan

    def _normalize_llm_plan(
        self,
        raw: dict[str, Any],
        question: str,
        anchor_date: dt.date,
        session_context: dict[str, Any],
        org_context: OrgContext | None,
    ) -> IntentPlan:
        intent = str(raw.get("intent") or "data_query").strip().lower()
        if intent not in ("data_query", "missing_source", "clarify", "chitchat", "out_of_scope"):
            intent = "data_query"

        rewritten = str(raw.get("rewritten_question") or question).strip() or question.strip()
        complexity = "complex" if str(raw.get("complexity", "simple")).strip().lower() == "complex" else "simple"
        raw_tables = raw.get("tables") if isinstance(raw.get("tables"), list) else []
        selected_tables = [
            str(t).strip() for t in dict.fromkeys(raw_tables) if str(t).strip() in self.catalog.table_map
        ][:8]

        raw_ent = raw.get("entities") if isinstance(raw.get("entities"), dict) else {}
        person_names = [str(x).strip() for x in (raw_ent.get("person_names") or []) if str(x).strip()]
        person_codes = [str(x).strip() for x in (raw_ent.get("person_codes") or []) if str(x).strip()]
        org_names = [str(x).strip() for x in (raw_ent.get("org_names") or []) if str(x).strip()]
        dict_keywords = [str(x).strip() for x in (raw_ent.get("dict_keywords") or []) if str(x).strip()]

        # Deterministic guardrail: always preserve explicit prisoner code or clear person pattern if missed
        det_name, det_code = extract_person(question)
        if det_code and det_code not in person_codes:
            person_codes.insert(0, det_code)
        if det_name and not person_names and not person_codes:
            person_names.append(det_name)

        # Strip any accidental time expressions from extracted person_names
        cleaned_names: list[str] = []
        for nm in person_names:
            c = re.sub(r"(?:近|最近|过去)\s*\d+\s*(?:天|日|周|月|年)", "", nm).strip()
            if c and c not in cleaned_names:
                cleaned_names.append(c)
        person_names = cleaned_names

        # Respect non-city org_context if user didn't specify a district
        if org_context and org_context.org_name and org_context.org_level != "city" and not org_names:
            org_names.append(org_context.org_name)

        # Time range reconciliation: prefer exact deterministic calculation when an explicit Chinese time phrase exists
        raw_tr = raw.get("time_range") if isinstance(raw.get("time_range"), dict) else {}
        det_time = extract_time_range(question, anchor_date)
        if det_time is not None:
            s_d, e_d, lbl = det_time
            time_range = IntentTimeRange(
                explicit=True,
                start_date=s_d,
                end_date=e_d,
                label=lbl,
                is_all_time=(s_d is None and e_d is None),
            )
        else:
            is_all = bool(raw_tr.get("is_all_time"))
            explicit = bool(raw_tr.get("explicit")) or is_all
            s_d = str(raw_tr.get("start_date")).strip() if raw_tr.get("start_date") else None
            e_d = str(raw_tr.get("end_date")).strip() if raw_tr.get("end_date") else None
            if s_d and not re.match(r"^\d{4}-\d{2}-\d{2}$", s_d):
                s_d = None
            if e_d and not re.match(r"^\d{4}-\d{2}-\d{2}$", e_d):
                e_d = None
            lbl = str(raw_tr.get("label") or "").strip()
            if not lbl:
                lbl = "历史累计" if is_all else (f"{s_d} 至 {e_d}" if s_d and e_d else "全部可用周期")
            time_range = IntentTimeRange(
                explicit=explicit and (bool(s_d and e_d) or is_all),
                start_date=None if is_all else s_d,
                end_date=None if is_all else e_d,
                label=lbl,
                is_all_time=is_all,
            )

        # Indicator distribution check (preserve 48-indicator dropdown experience)
        is_ind = bool(raw.get("is_indicator_distribution"))
        ind_code = str(raw.get("indicator_code") or "").strip() or None
        if ind_code and ind_code not in self.catalog.indicator_map:
            ind_code = None
        if any(k in question for k in ("指标分布", "危险性评估指标", "三级指标")):
            is_ind = True
            ind_code = ind_code or self.themes._match_indicator_code(question) or "ind_02"
            if intent == "missing_source":
                intent = "data_query"

        # Security/guard pressure tests (explicit write keywords or banned table names) must flow through data_query -> guard!
        if _TABLE_LITERAL_RE.search(question) or re.search(
            r"\b(DROP|DELETE|UPDATE|INSERT|TRUNCATE|ALTER|SHOW|INFORMATION_SCHEMA)\b",
            question,
            flags=re.IGNORECASE,
        ):
            intent = "data_query"

        return IntentPlan(
            intent=intent,  # type: ignore[arg-type]
            rewritten_question=rewritten,
            complexity=complexity,  # type: ignore[arg-type]
            tables=selected_tables,
            entities=IntentEntities(
                person_names=person_names,
                person_codes=person_codes,
                org_names=org_names,
                dict_keywords=dict_keywords,
            ),
            time_range=time_range,
            is_indicator_distribution=is_ind,
            indicator_code=ind_code,
            missing_source_reason=str(raw.get("missing_source_reason") or "").strip() or None,
            clarification_question=str(raw.get("clarification_question") or "").strip() or None,
        )

    def _plan_offline(
        self,
        question: str,
        anchor_date: dt.date,
        session_context: dict[str, Any],
        org_context: OrgContext | None,
    ) -> IntentPlan:
        """Lightweight rule fallback when LLM_API_KEY is not configured."""
        q = question.strip()
        q_lower = q.lower()
        filters = self.themes.parse_filters(q, session_context, org_context)

        is_greeting = any(p in q_lower for p in _CHITCHAT_ONLY_PATTERNS) and len(q) <= 18
        if is_greeting:
            return IntentPlan(intent="chitchat", rewritten_question=q)

        if any(k in q for k in ("调查评估", "委托来源", "审前调查")):
            return IntentPlan(
                intent="missing_source",
                rewritten_question=q,
                missing_source_reason="当前业务库尚未接入审前调查评估源数据，暂无法统计委托机关、按期完成率与评估建议。",
            )

        is_ind = any(k in q for k in ("指标分布", "危险性评估指标", "三级指标", "文化程度的数量", "文化程度占比"))
        ind_code = self.themes._match_indicator_code(q) if is_ind else None

        det_time = extract_time_range(q, anchor_date)
        if det_time is not None:
            s_d, e_d, lbl = det_time
            tr = IntentTimeRange(
                explicit=True,
                start_date=s_d,
                end_date=e_d,
                label=lbl,
                is_all_time=(s_d is None and e_d is None),
            )
        elif session_context.get("start_date") and session_context.get("end_date"):
            tr = IntentTimeRange(
                explicit=True,
                start_date=session_context["start_date"],
                end_date=session_context["end_date"],
                label=session_context.get("time_label") or f"{session_context['start_date']} 至 {session_context['end_date']}",
            )
        else:
            tr = IntentTimeRange(explicit=False, label="全部可用周期")

        org_names: list[str] = []
        det_org = extract_district(q) or filters.org_name
        if det_org:
            org_names.append(det_org)

        # Build context-completed rewritten question
        parts: list[str] = []
        if det_org and det_org not in q and det_org[:-1] not in q:
            parts.append(det_org)
        if tr.explicit and tr.label not in q and not any(k in q for k in ("本月", "上月", "本季", "今年", "近", "昨天", "202")):
            parts.append(tr.label)
        rewritten = f"{' '.join(parts)} {q}".strip() if parts else q

        is_complex = any(
            k in q
            for k in ("且", "从未", "没有", "环比", "每区前", "每个区", "横向对比", "以及", "同时", "分别统计")
        )
        return IntentPlan(
            intent="data_query",
            rewritten_question=rewritten,
            complexity="complex" if is_complex else "simple",
            entities=IntentEntities(
                person_names=[filters.person_name] if filters.person_name else [],
                person_codes=[filters.person_code] if filters.person_code else [],
                org_names=org_names,
            ),
            time_range=tr,
            is_indicator_distribution=is_ind,
            indicator_code=ind_code or ("ind_02" if is_ind else None),
        )
