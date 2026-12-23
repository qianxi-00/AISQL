"""Deterministic theme executor for 4 live themes, 4 partial/pending themes, overview, and 48 indicators."""

from __future__ import annotations

import calendar
import datetime as dt
import re
import time
from dataclasses import dataclass
from typing import Any

from app.db.engine import DatabaseClient, mask_code, mask_name
from app.db.guard import SqlGuard
from app.schemas import (
    DataStatus,
    DisambiguationOption,
    DistributionItem,
    IndicatorDistributionResponse,
    IndicatorGroup,
    IndicatorItem,
    KpiItem,
    OrgContext,
    OverviewResponse,
    ResultCardPayload,
    ThemeMeta,
    TraceItem,
)
from app.semantic.loader import SemanticCatalog

GZ_DISTRICTS = [
    "天河区",
    "南沙区",
    "白云区",
    "黄埔区",
    "越秀区",
    "花都区",
    "番禺区",
    "海珠区",
    "荔湾区",
    "增城区",
    "从化区",
]

_DISTRICT_SHORT_MAP = {d[:-1]: d for d in GZ_DISTRICTS}

# Stopwords that must never be treated as a Chinese person name
_PERSON_STOPWORDS = {
    "本月", "上月", "今年", "本年", "季度", "本季", "全市", "各区", "全区", "城区",
    "日常", "定位", "预警", "监管", "矫正", "在矫", "解矫", "概况", "统计", "排名",
    "画像", "调查", "评估", "方案", "危险", "指标", "分布", "文化", "年龄", "罪名",
    "请假", "外出", "执行", "变更", "公益", "教育", "谈话", "走访", "汇报", "心理",
    "电话", "外呼", "抽查", "越界", "缺卡", "超时", "人员", "对象", "数据", "详情",
    "明细", "情况", "记录", "查询", "查看", "帮我", "请问", "一下", "什么", "哪些",
    "多少", "最近", "一个", "所有", "全部", "广州", "司法", "社区", "重点", "普通",
    "特殊", "缓刑", "管制", "假释", "移出", "终止", "期满", "新增", "减少",
}


@dataclass
class QueryFilters:
    org_name: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    time_label: str = "全部可用周期"
    person_name: str | None = None
    person_code: str | None = None
    indicator_code: str | None = None

    def to_context_dict(self) -> dict[str, Any]:
        time_range = (
            f"{self.start_date} 至 {self.end_date}"
            if self.start_date and self.end_date
            else self.time_label
        )
        return {
            "org_name": self.org_name,
            "time_range": time_range,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "time_label": self.time_label,
            "person_name": self.person_name,
            "person_code": self.person_code,
        }


def extract_district(text: str) -> str | None:
    if "全市" in text or "广州市" in text and not any(d in text for d in GZ_DISTRICTS):
        return None
    for full in GZ_DISTRICTS:
        if full in text:
            return full
    for short, full in _DISTRICT_SHORT_MAP.items():
        if short in text:
            return full
    return None


_CN_DIGIT_MAP = {
    "零": 0, "一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
    "五": 5, "六": 6, "七": 7, "八": 8, "九": 9,
}

_DATE_RANGE_RE = re.compile(
    r"(\d{4}[-/]\d{1,2}[-/]\d{1,2})\s*(?:至|到|~|-)\s*(\d{4}[-/]\d{1,2}[-/]\d{1,2})"
)
_YEAR_MONTH_RE = re.compile(r"(20\d{2})\s*[年\-/]\s*(\d{1,2})\s*月?")
_REL_TIME_RE = re.compile(
    r"(?:近|最近|过去|前)\s*(\d+|[一二两三四五六七八九十]+)\s*(?:个)?\s*(天|日|周|星期|月|年)"
)
_STATIC_TIME_RE = re.compile(
    r"历史累计|历史上|历史|历年|本季度|本季|这个月|上个月|这一周|上一周|"
    r"今天|今日|当天|昨天|昨日|前天|本周|这周|上周|本月|当月|上月|今年|本年|最近|近期"
)


def _parse_cn_number(raw: str) -> int | None:
    s = raw.strip()
    if not s:
        return None
    if s.isdigit():
        val = int(s)
        return val if val > 0 else None
    if s == "十":
        return 10
    if "十" in s:
        parts = s.split("十", 1)
        tens = _CN_DIGIT_MAP.get(parts[0], 1) if parts[0] else 1
        ones = _CN_DIGIT_MAP.get(parts[1], 0) if parts[1] else 0
        val = tens * 10 + ones
        return val if val > 0 else None
    if len(s) == 1 and s in _CN_DIGIT_MAP:
        val = _CN_DIGIT_MAP[s]
        return val if val > 0 else None
    return None


def strip_time_expressions(text: str) -> str:
    """Remove recognized relative/absolute Chinese time phrases so they never pollute entity extraction."""
    s = _DATE_RANGE_RE.sub(" ", text)
    s = _YEAR_MONTH_RE.sub(" ", s)
    s = _REL_TIME_RE.sub(" ", s)
    s = _STATIC_TIME_RE.sub(" ", s)
    return re.sub(r"\s+", " ", s).strip()


def extract_time_range(text: str, anchor_date: dt.date) -> tuple[str | None, str | None, str] | None:
    """Parse relative and absolute Chinese time expressions anchored at anchor_date."""
    # 1. Explicit YYYY-MM-DD ~ YYYY-MM-DD
    m_range = _DATE_RANGE_RE.search(text)
    if m_range:
        s = _norm_date(m_range.group(1))
        e = _norm_date(m_range.group(2))
        return s, e, f"{s} 至 {e}"

    # 2. Explicit YYYY年MM月 or YYYY-MM
    m_ym = _YEAR_MONTH_RE.search(text)
    if m_ym:
        y, mo = int(m_ym.group(1)), int(m_ym.group(2))
        if 1 <= mo <= 12:
            last_day = calendar.monthrange(y, mo)[1]
            s = f"{y:04d}-{mo:02d}-01"
            e = f"{y:04d}-{mo:02d}-{last_day:02d}"
            return s, e, f"{y}年{mo:02d}月"

    # 3. Universal relative window: (近|最近|过去|前) + N + (天|日|周|星期|月|年)
    m_rel = _REL_TIME_RE.search(text)
    if m_rel:
        n = _parse_cn_number(m_rel.group(1))
        unit = m_rel.group(2)
        if n is not None:
            if unit in ("天", "日"):
                # Inclusive N-day window ending on anchor_date (e.g. 近3天 -> anchor-2 .. anchor)
                s = (anchor_date - dt.timedelta(days=max(n - 1, 0))).strftime("%Y-%m-%d")
            elif unit in ("周", "星期"):
                s = (anchor_date - dt.timedelta(days=max(n * 7 - 1, 0))).strftime("%Y-%m-%d")
            elif unit == "月":
                s = (anchor_date - dt.timedelta(days=n * 30)).strftime("%Y-%m-%d")
            else:  # 年
                s = (anchor_date - dt.timedelta(days=n * 365)).strftime("%Y-%m-%d")
            e = anchor_date.strftime("%Y-%m-%d")
            return s, e, f"{s} 至 {e}"

    # 4. Single-day & calendar windows
    if any(k in text for k in ("今天", "今日", "当天")):
        d = anchor_date.strftime("%Y-%m-%d")
        return d, d, f"{d} 至 {d}"

    if any(k in text for k in ("昨天", "昨日")):
        d = (anchor_date - dt.timedelta(days=1)).strftime("%Y-%m-%d")
        return d, d, f"{d} 至 {d}"

    if "前天" in text:
        d = (anchor_date - dt.timedelta(days=2)).strftime("%Y-%m-%d")
        return d, d, f"{d} 至 {d}"

    if any(k in text for k in ("本周", "这周", "这一周")):
        s = (anchor_date - dt.timedelta(days=anchor_date.weekday())).strftime("%Y-%m-%d")
        e = anchor_date.strftime("%Y-%m-%d")
        return s, e, f"{s} 至 {e}"

    if any(k in text for k in ("上周", "上一周")):
        this_mon = anchor_date - dt.timedelta(days=anchor_date.weekday())
        prev_mon = this_mon - dt.timedelta(days=7)
        prev_sun = this_mon - dt.timedelta(days=1)
        s = prev_mon.strftime("%Y-%m-%d")
        e = prev_sun.strftime("%Y-%m-%d")
        return s, e, f"{s} 至 {e}"

    if any(k in text for k in ("本月", "当月", "这个月")):
        s = anchor_date.replace(day=1).strftime("%Y-%m-%d")
        e = anchor_date.strftime("%Y-%m-%d")
        return s, e, f"{s} 至 {e}"

    if any(k in text for k in ("上月", "上个月")):
        first_this = anchor_date.replace(day=1)
        last_prev = first_this - dt.timedelta(days=1)
        first_prev = last_prev.replace(day=1)
        s = first_prev.strftime("%Y-%m-%d")
        e = last_prev.strftime("%Y-%m-%d")
        return s, e, f"{s} 至 {e}"

    if "本季度" in text or "本季" in text:
        q_month = ((anchor_date.month - 1) // 3) * 3 + 1
        s = anchor_date.replace(month=q_month, day=1).strftime("%Y-%m-%d")
        e = anchor_date.strftime("%Y-%m-%d")
        return s, e, f"{s} 至 {e}"

    if "今年" in text or "本年" in text:
        s = anchor_date.replace(month=1, day=1).strftime("%Y-%m-%d")
        e = anchor_date.strftime("%Y-%m-%d")
        return s, e, f"{s} 至 {e}"

    if any(k in text for k in ("历史上", "历史累计", "历史", "历年", "累计", "全量", "全部")):
        return None, None, "历史累计"

    return None


def _norm_date(raw: str) -> str:
    parts = re.split(r"[-/]", raw)
    return f"{int(parts[0]):04d}-{int(parts[1]):02d}-{int(parts[2]):02d}"


_PERSON_BAD_SUBSTRINGS = (
    "全市", "各区", "全区", "本市", "广州", "区局", "司法所",
    "统计", "对比", "数量", "人数", "占比", "排名", "概况", "概览", "汇总", "趋势", "分布",
    "预警", "异常", "明细", "全部", "所有", "哪些", "多少", "什么", "超过", "以上", "以下",
    "本月", "上月", "本季", "季度", "今年", "本周", "上周", "今天", "昨天", "前天", "最近", "近期",
    "日常", "监管", "矫正", "在矫", "解矫", "评估", "指标", "方案", "定位", "打卡",
    "请假", "外出", "收解矫", "执行地", "人员", "对象", "公益", "教育", "谈话", "走访",
    "汇报", "心理", "电话", "外呼", "抽查", "罪名", "缓刑", "管制", "假释", "风险",
    "怎么样", "如何", "正常吗", "有没有", "是否", "情况",
)

_PERSON_SCOPED_RE = re.compile(
    r"^(?:请帮我|帮我|请问|请)?\s*"
    r"(?:查询|查一下|查看|看看|查(?!无))?\s*"
    r"([\u4e00-\u9fffA-Za-z0-9]{1,12}?)\s*"
    r"(?:的)?\s*"
    r"(?:有没有|有无|是否)?\s*"
    r"(?:日常定位|定位情况|定位明细|定位记录|定位|"
    r"打卡情况|打卡明细|打卡记录|打卡|"
    r"缺卡|越界|超时|矫正方案|个人档案|档案|"
    r"请假记录|请假情况|请假|月度考核|考核情况|谈话记录|走访记录|汇报记录|方案|"
    r"情况|怎么样|如何|正常吗)"
)

_AGGREGATE_SKIP_KEYWORDS = ("统计", "对比", "排名", "占比", "趋势", "各区", "全市", "概况", "概览", "汇总")


def extract_person(
    text: str,
    known_names: list[str] | None = None,
) -> tuple[str | None, str | None]:
    """Extract prisoner code or personal name (strips time phrases first, tolerates spaces, optional DB name lookup)."""
    raw = text.strip()
    # 1. Explicit prisoner code e.g. 编号 44010620260001
    m_code = re.search(
        r"(?:编号|人员编号|SQJZRYBH)\s*[:：]?\s*([A-Za-z0-9_-]{6,32})",
        raw,
        flags=re.IGNORECASE,
    )
    if m_code:
        return None, m_code.group(1)

    # 2. Strip time expressions first so "近3天" / "昨天" / "近一个月" NEVER leak into the extracted name!
    cleaned = strip_time_expressions(raw)

    # 3. Explicit labeled name (requires explicit separator 为/是/叫/:/：)
    m_label = re.search(
        r"(?:姓名|矫正对象|人员姓名)\s*(?:为|是|叫|:|：)\s*([\u4e00-\u9fffA-Za-z0-9]{1,12})",
        cleaned,
    )
    if m_label:
        cand = m_label.group(1).strip()
        if _is_valid_person_candidate(cand):
            return cand, None

    # 4. Skip clearly aggregate/citywide analytical prompts
    if any(kw in raw for kw in _AGGREGATE_SKIP_KEYWORDS):
        return None, None

    # 5. Person-scoped regex (works with or without spaces, time-before or time-after)
    m_scoped = _PERSON_SCOPED_RE.match(cleaned)
    if m_scoped:
        cand = m_scoped.group(1).strip()
        if _is_valid_person_candidate(cand):
            return cand, None

    # 6. Fallback: match against lightweight cached known DB names (len >= 2, longest first)
    if known_names:
        for nm in known_names:
            if len(nm) >= 2 and nm in cleaned and _is_valid_person_candidate(nm):
                return nm, None

    return None, None


def _is_valid_person_candidate(name: str) -> bool:
    if not name or len(name) > 12:
        return False
    if name in _PERSON_STOPWORDS:
        return False
    if name.isdigit():
        return False
    if any(name == d or name == d[:-1] for d in GZ_DISTRICTS):
        return False
    if any(tok in name for tok in _PERSON_BAD_SUBSTRINGS):
        return False
    return True


def _pct(value: float | int, total: float | int) -> float:
    if not total:
        return 0.0
    return round(float(value) / float(total) * 100.0, 1)


def _fmt_int(val: Any) -> str:
    try:
        return f"{int(val or 0):,}"
    except (TypeError, ValueError):
        return str(val or "0")


class ThemeExecutor:
    """Executes verified SQL queries for structured themes, overview KPIs, and indicators."""

    DEFAULT_DATA_AS_OF = "2026-12-22"
    CACHE_TTL_SEC = 300.0

    def __init__(
        self,
        catalog: SemanticCatalog,
        db: DatabaseClient,
        guard: SqlGuard,
    ) -> None:
        self.catalog = catalog
        self.db = db
        self.guard = guard
        self._cached_data_as_of: str | None = None
        self._data_as_of_ts: float = 0.0
        self._known_names_cache: list[str] = []
        self._known_names_ts: float = 0.0

    def _fmt_name(self, name: str | None) -> str:
        if self.db.settings.mask_pii:
            return mask_name(name)
        return str(name).strip() if name else "未知"

    def _fmt_code(self, code: str | None) -> str:
        if self.db.settings.mask_pii:
            return mask_code(code)
        return str(code).strip() if code else ""

    def get_data_as_of(self) -> str:
        """Query latest date in t_sj_localinfo_check with 5-minute TTL cache."""
        now = time.monotonic()
        if self._cached_data_as_of and (now - self._data_as_of_ts) < self.CACHE_TTL_SEC:
            return self._cached_data_as_of
        if not self.db.settings.db_configured:
            return self.DEFAULT_DATA_AS_OF
        try:
            res = self._run_guarded(
                "SELECT MAX(time) AS max_d FROM t_sj_localinfo_check WHERE status = 0"
            )
            max_d = res.rows[0].get("max_d") if res.rows else None
            if max_d:
                self._cached_data_as_of = str(max_d)[:10]
                self._data_as_of_ts = now
                return self._cached_data_as_of
        except Exception:
            pass
        return self._cached_data_as_of or self.DEFAULT_DATA_AS_OF

    def _get_known_names(self) -> list[str]:
        """Lightweight 5-minute TTL cache of real_name values to assist colloquial person recognition."""
        now = time.monotonic()
        if self._known_names_ts > 0 and (now - self._known_names_ts) < self.CACHE_TTL_SEC:
            return self._known_names_cache
        if not self.db.settings.db_configured:
            return []
        try:
            res = self._run_guarded(
                "SELECT DISTINCT real_name FROM t_sj_prisonerinfo "
                "WHERE real_name IS NOT NULL AND TRIM(real_name) <> '' LIMIT 500"
            )
            names = [
                str(r["real_name"]).strip()
                for r in res.rows
                if r.get("real_name") and len(str(r["real_name"]).strip()) >= 2
            ]
            names.sort(key=len, reverse=True)
            self._known_names_cache = names
            self._known_names_ts = now
            return names
        except Exception:
            return self._known_names_cache

    def _anchor_date(self) -> dt.date:
        as_of = self.get_data_as_of()
        try:
            return dt.date.fromisoformat(as_of)
        except ValueError:
            return dt.date(2026, 12, 22)

    def _run_guarded(
        self,
        sql: str,
        params: dict[str, Any] | None = None,
        traces: list[TraceItem] | None = None,
        title: str = "执行只读 SQL 查询",
    ):
        g = self.guard.validate_and_rewrite(sql)
        if not g.ok:
            raise ValueError(f"SQL Guard rejected theme query: {g.error}")
        res = self.db.execute_readonly(g.sql, params=params)
        if traces is not None:
            traces.append(
                TraceItem(
                    step="execute_sql",
                    title=title,
                    status="done",
                    duration_ms=res.duration_ms,
                    detail={
                        "tables": g.tables_referenced,
                        "sql": g.sql,
                        "guard_checks": g.checks,
                        "row_count": res.row_count,
                    },
                )
            )
        return res

    def parse_filters(
        self,
        question: str,
        session_context: dict[str, Any] | None = None,
        org_context: OrgContext | None = None,
    ) -> QueryFilters:
        ctx = session_context or {}
        anchor = self._anchor_date()

        # District resolution
        explicit_city = "全市" in question
        explicit_org = extract_district(question)
        if explicit_org:
            org_name = explicit_org
        elif explicit_city:
            org_name = None
        elif org_context and org_context.org_name and org_context.org_level != "city":
            org_name = org_context.org_name
        else:
            org_name = ctx.get("org_name")

        # Time range resolution
        parsed_time = extract_time_range(question, anchor)
        if parsed_time:
            start_date, end_date, time_label = parsed_time
        elif ctx.get("start_date") and ctx.get("end_date"):
            start_date = ctx["start_date"]
            end_date = ctx["end_date"]
            time_label = ctx.get("time_label") or f"{start_date} 至 {end_date}"
        else:
            # Default to current month of data_as_of
            start_date = anchor.replace(day=1).strftime("%Y-%m-%d")
            end_date = anchor.strftime("%Y-%m-%d")
            time_label = f"{start_date} 至 {end_date}"

        # Person resolution (first strip time expressions + regex; fallback to cached known DB names)
        person_name, person_code = extract_person(question, known_names=None)
        if not person_name and not person_code:
            person_name, person_code = extract_person(question, known_names=self._get_known_names())
        if not person_name and not person_code and any(
            kw in question for kw in ("他", "她", "该人", "这个人", "本人")
        ):
            person_name = ctx.get("person_name")
            person_code = ctx.get("person_code")

        # Indicator resolution
        indicator_code = self._match_indicator_code(question)

        return QueryFilters(
            org_name=org_name,
            start_date=start_date,
            end_date=end_date,
            time_label=time_label,
            person_name=person_name,
            person_code=person_code,
            indicator_code=indicator_code,
        )

    def _match_indicator_code(self, question: str) -> str | None:
        m = re.search(r"\b(ind_\d{2})\b", question.lower())
        if m and m.group(1) in self.catalog.indicator_map:
            return m.group(1)
        for code, info in self.catalog.indicator_map.items():
            # Strip leading "1. " prefix
            pure = re.sub(r"^\d+\.\s*", "", info.get("label", ""))
            if pure and len(pure) >= 2 and pure in question:
                return code
        if "学历" in question or "文化" in question:
            return "ind_02"
        if "年龄" in question:
            return "ind_01"
        if "矫正类型" in question or "矫正类别" in question:
            return "ind_06"
        if "矫正期限" in question:
            return "ind_07"
        return None

    # ------------------------------------------------------------------
    # Overview & Indicators endpoints
    # ------------------------------------------------------------------
    def get_overview(self) -> OverviewResponse:
        meta = self.catalog.overview_meta
        as_of = self.get_data_as_of()
        anchor = self._anchor_date()
        month_start = anchor.replace(day=1).strftime("%Y-%m-%d")
        month_prefix = anchor.strftime("%Y-%m")

        kpi_values: dict[str, tuple[str, DataStatus]] = {
            "in_correction": ("--", "pending_source"),
            "monthly_new": ("--", "pending_source"),
            "monthly_reduced": ("--", "pending_source"),
            "location_alerts": ("--", "pending_source"),
            "risk_assessments": ("--", "pending_source"),
        }

        if self.db.settings.db_configured:
            try:
                r1 = self._run_guarded(
                    """
                    SELECT
                      SUM(CASE WHEN is_del = 0 AND correction_status = '11' THEN 1 ELSE 0 END) AS active_cnt,
                      SUM(CASE WHEN is_del = 0 AND correction_status = '11'
                                AND COALESCE(start_time, create_time) >= :month_start
                                AND COALESCE(start_time, create_time) <= CONCAT(:end_date, ' 23:59:59')
                               THEN 1 ELSE 0 END) AS new_cnt,
                      SUM(CASE WHEN is_del = 1
                                AND COALESCE(actual_end_time, end_time, update_time) >= :month_start
                                AND COALESCE(actual_end_time, end_time, update_time) <= CONCAT(:end_date, ' 23:59:59')
                               THEN 1 ELSE 0 END) AS reduced_cnt,
                      SUM(CASE WHEN risk_level_code IN (1, 2, 3) THEN 1 ELSE 0 END) AS risk_cnt
                    FROM t_sj_prisonerinfo
                    """,
                    params={"month_start": month_start, "end_date": as_of},
                )
                row1 = r1.rows[0] if r1.rows else {}
                kpi_values["in_correction"] = (_fmt_int(row1.get("active_cnt")), "live")
                kpi_values["monthly_new"] = (_fmt_int(row1.get("new_cnt")), "live")
                kpi_values["monthly_reduced"] = (_fmt_int(row1.get("reduced_cnt")), "live")
                kpi_values["risk_assessments"] = (_fmt_int(row1.get("risk_cnt")), "partial")

                r2 = self._run_guarded(
                    """
                    SELECT
                      SUM(CASE WHEN submit = 0 THEN 1 ELSE 0 END)
                      + SUM(CASE WHEN out_time = 1 THEN 1 ELSE 0 END)
                      + SUM(CASE WHEN out_city = 1 THEN 1 ELSE 0 END) AS alert_cnt
                    FROM t_sj_localinfo_check
                    WHERE status = 0 AND DATE_FORMAT(time, '%Y-%m') = :month_prefix
                    """,
                    params={"month_prefix": month_prefix},
                )
                row2 = r2.rows[0] if r2.rows else {}
                kpi_values["location_alerts"] = (_fmt_int(row2.get("alert_cnt")), "live")
            except Exception:
                pass

        kpis = [
            KpiItem(
                id=k["id"],
                label=k["label"],
                value=kpi_values.get(k["id"], ("--", "pending_source"))[0],
                unit=k.get("unit", ""),
                prompt=k.get("prompt"),
                data_status=kpi_values.get(k["id"], ("--", k.get("data_status", "live")))[1],
            )
            for k in self.catalog.overview_kpis
        ]

        themes = [
            ThemeMeta(
                id=t["id"],
                label=t["label"],
                prompt=t["prompt"],
                data_status=t.get("data_status", "live"),
            )
            for t in self.catalog.themes
        ]

        indicator_groups = [
            IndicatorGroup(
                group=g["group"],
                items=[IndicatorItem(code=it["code"], label=it["label"]) for it in g.get("items", [])],
            )
            for g in self.catalog.indicator_groups
        ]

        return OverviewResponse(
            title=meta.get("title", "社区矫正数据助手"),
            greeting=meta.get("greeting", "你好，我是 智能问数 助手"),
            description=meta.get("description", ""),
            subtitle=meta.get("subtitle", "广州社区矫正数据概览 · 广州市司法局"),
            data_as_of=as_of,
            kpis=kpis,
            themes=themes,
            indicator_groups=indicator_groups,
        )

    def query_indicator(
        self,
        code: str,
        org_name: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
        traces: list[TraceItem] | None = None,
    ) -> IndicatorDistributionResponse:
        info = self.catalog.indicator_map.get(code)
        if not info:
            return IndicatorDistributionResponse(
                code=code,
                label=code,
                data_status="pending_source",
                sample_note="未找到对应的指标编码",
                items=[],
            )

        label = info["label"]
        live_field = info.get("live_field")
        if not live_field:
            return IndicatorDistributionResponse(
                code=code,
                label=label,
                data_status="pending_source",
                sample_note="当前测试库尚未接入该危险性评估采集源表，等待产品确认数据源",
                items=[DistributionItem(name="待接入数据源（未采集）", value=0, percent=0.0)],
            )

        if not self.db.settings.db_configured:
            return IndicatorDistributionResponse(
                code=code,
                label=label,
                data_status="pending_source",
                sample_note="数据库未配置，暂无法实时统计",
                items=[],
            )

        org_filter_sql = " AND s.org_area = :org_name" if org_name else ""
        params: dict[str, Any] = {"org_name": org_name} if org_name else {}

        try:
            if live_field == "age":
                params["as_of_date"] = self.get_data_as_of()
                sql = f"""
                    SELECT
                      CASE
                        WHEN eff_age IS NULL OR eff_age <= 0 THEN '未填写'
                        WHEN eff_age < 18 THEN '18周岁以下'
                        WHEN eff_age BETWEEN 18 AND 25 THEN '18-25周岁'
                        WHEN eff_age BETWEEN 26 AND 59 THEN '26-59周岁'
                        ELSE '60周岁及以上'
                      END AS bucket,
                      COUNT(*) AS cnt
                    FROM (
                      SELECT
                        COALESCE(
                          NULLIF(p.age, 0),
                          CASE WHEN p.birth IS NOT NULL THEN TIMESTAMPDIFF(YEAR, p.birth, :as_of_date) END,
                          CASE WHEN s.CSRQ IS NOT NULL THEN TIMESTAMPDIFF(YEAR, s.CSRQ, :as_of_date) END
                        ) AS eff_age
                      FROM t_sj_prisonerinfo p
                      LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
                      WHERE p.is_del = 0 AND p.correction_status = '11'{org_filter_sql}
                    ) age_src
                    GROUP BY bucket
                    ORDER BY cnt DESC
                """
            elif live_field == "whcd":
                sql = f"""
                    SELECT
                      COALESCE(
                        d.name,
                        NULLIF(TRIM(s.WHCD), ''),
                        NULLIF(TRIM(p.xl), ''),
                        '未填写'
                      ) AS bucket,
                      COUNT(*) AS cnt
                    FROM t_sj_prisonerinfo p
                    LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
                    LEFT JOIN t_sj_terminal_dict d
                      ON d.type = 'WHCD'
                     AND d.code = CASE
                           WHEN CHAR_LENGTH(COALESCE(NULLIF(TRIM(s.WHCD), ''), NULLIF(TRIM(p.xl), ''))) = 1
                           THEN LPAD(COALESCE(NULLIF(TRIM(s.WHCD), ''), NULLIF(TRIM(p.xl), '')), 2, '0')
                           ELSE COALESCE(NULLIF(TRIM(s.WHCD), ''), NULLIF(TRIM(p.xl), ''))
                         END
                    WHERE p.is_del = 0 AND p.correction_status = '11'{org_filter_sql}
                    GROUP BY bucket
                    ORDER BY cnt DESC
                """
            elif live_field == "jzlb":
                sql = f"""
                    SELECT
                      CASE
                        WHEN p.jzlb IN ('01', '1', '管制') THEN '管制'
                        WHEN p.jzlb IN ('02', '2', '缓刑') THEN '缓刑'
                        WHEN p.jzlb IN ('03', '3', '假释') THEN '假释'
                        WHEN p.jzlb IN ('04', '4', '暂予监外执行') THEN '暂予监外执行'
                        WHEN p.jzlb IS NULL OR TRIM(p.jzlb) = '' THEN '未填写'
                        ELSE '其他'
                      END AS bucket,
                      COUNT(*) AS cnt
                    FROM t_sj_prisonerinfo p
                    LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
                    WHERE p.is_del = 0 AND p.correction_status = '11'{org_filter_sql}
                    GROUP BY bucket
                    ORDER BY cnt DESC
                """
            elif live_field == "term":
                sql = f"""
                    SELECT
                      CASE
                        WHEN p.start_time IS NULL OR p.end_time IS NULL THEN '未填写'
                        WHEN TIMESTAMPDIFF(MONTH, p.start_time, p.end_time) <= 6 THEN '6个月及以下'
                        WHEN TIMESTAMPDIFF(MONTH, p.start_time, p.end_time) <= 36 THEN '6个月至3年'
                        ELSE '3年以上'
                      END AS bucket,
                      COUNT(*) AS cnt
                    FROM t_sj_prisonerinfo p
                    LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
                    WHERE p.is_del = 0 AND p.correction_status = '11'{org_filter_sql}
                    GROUP BY bucket
                    ORDER BY cnt DESC
                """
            elif live_field == "charge_top":
                sql = f"""
                    SELECT
                      COALESCE(d.name, p.charge, '未填写') AS bucket,
                      COUNT(*) AS cnt
                    FROM t_sj_prisonerinfo p
                    LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
                    LEFT JOIN t_sj_terminal_dict d ON d.type = 'ZM' AND d.code = p.charge
                    WHERE p.is_del = 0 AND p.correction_status = '11'{org_filter_sql}
                    GROUP BY bucket
                    ORDER BY cnt DESC
                    LIMIT 10
                """
            else:  # tag_performance
                sql = """
                    SELECT
                      COALESCE(tag_name, '未标注') AS bucket,
                      COUNT(*) AS cnt
                    FROM correction_person_tag_relation
                    WHERE deleted = 0
                    GROUP BY bucket
                    ORDER BY cnt DESC
                """

            res = self._run_guarded(sql, params=params, traces=traces, title=f"查询指标「{label}」分布")
            total = sum(int(r.get("cnt") or 0) for r in res.rows)
            items = [
                DistributionItem(
                    name=str(r.get("bucket") or "未填写"),
                    value=int(r.get("cnt") or 0),
                    percent=_pct(r.get("cnt") or 0, total),
                )
                for r in res.rows
            ]
            scope = org_name or "全市"
            return IndicatorDistributionResponse(
                code=code,
                label=label,
                data_status="live" if live_field != "tag_performance" else "partial",
                sample_note=f"样本 {total} 人（{scope} · 实时业务库）",
                items=items,
            )
        except Exception as exc:
            return IndicatorDistributionResponse(
                code=code,
                label=label,
                data_status="pending_source",
                sample_note=f"实时查询失败：{exc}",
                items=[],
            )

    # ------------------------------------------------------------------
    # Theme execution dispatch
    # ------------------------------------------------------------------
    def execute_theme(
        self,
        theme_id: str,
        question: str,
        filters: QueryFilters,
    ) -> tuple[ResultCardPayload, list[TraceItem]]:
        traces: list[TraceItem] = []

        if theme_id == "investigation":
            return self._theme_investigation(filters), traces
        if theme_id == "indicator":
            return self._theme_indicator(filters, traces), traces

        if not self.db.settings.db_configured:
            return self._db_offline_card(theme_id, question, filters), traces

        try:
            if theme_id in ("overview", "portrait"):
                return self._theme_overview_or_portrait(theme_id, filters, traces), traces
            if theme_id == "change":
                return self._theme_change(filters, traces), traces
            if theme_id == "supervision":
                return self._theme_supervision(filters, traces), traces
            if theme_id == "location":
                return self._theme_location(filters, traces), traces
            if theme_id == "plan":
                return self._theme_plan(filters, traces), traces
            if theme_id == "risk":
                return self._theme_risk(filters, traces), traces
            return self._theme_overview_or_portrait("overview", filters, traces), traces
        except Exception as exc:
            traces.append(
                TraceItem(
                    step="execute_sql",
                    title="业务库查询异常",
                    status="error",
                    detail={"error": str(exc)},
                )
            )
            return self._db_offline_card(theme_id, question, filters, reason=str(exc)), traces

    def _db_offline_card(
        self,
        theme_id: str,
        question: str,
        filters: QueryFilters,
        reason: str | None = None,
    ) -> ResultCardPayload:
        notice = (
            f"数据库连接不可用（{reason}），暂无法返回实时数据。请确认项目根目录 `.env` 中的只读数据库连接配置。"
            if reason
            else "当前尚未配置业务数据库连接（`.env` 中 DB_HOST/DB_USER/DB_PASSWORD/DB_NAME 为空或占位值），配置后即可实时查询 `gz_correction` 只读库。"
        )
        return ResultCardPayload(
            title=question[:40],
            scope_note="当前处于无数据库连接状态，展示接口结构与待配置提示。",
            summary="暂未连接到广州社区矫正只读业务库，完成 `.env` 数据库配置后即可实时返回统计结果。",
            meta=[filters.org_name or "广州市司法局", filters.time_label, "数据源待连接"],
            data_status="pending_source",
            notice=notice,
            blocks=[],
            suggestions=["查看当前在矫概况", "查询各区定位异常统计"],
        )

    # ------------------------------------------------------------------
    # Live Theme 1: 在矫概览 & 人员画像
    # ------------------------------------------------------------------
    def _theme_overview_or_portrait(
        self,
        theme_id: str,
        filters: QueryFilters,
        traces: list[TraceItem],
    ) -> ResultCardPayload:
        org = filters.org_name
        org_where = " AND s.org_area = :org_name" if org else ""
        has_time = bool(filters.start_date and filters.end_date)
        params: dict[str, Any] = {}
        if has_time:
            params["start_date"] = filters.start_date
            params["end_date"] = filters.end_date
        if org:
            params["org_name"] = org

        new_time_cond = (
            " AND COALESCE(p.start_time, p.create_time) >= :start_date"
            " AND COALESCE(p.start_time, p.create_time) <= CONCAT(:end_date, ' 23:59:59')"
            if has_time
            else ""
        )
        red_time_cond = (
            " AND COALESCE(p.actual_end_time, p.end_time, p.update_time) >= :start_date"
            " AND COALESCE(p.actual_end_time, p.end_time, p.update_time) <= CONCAT(:end_date, ' 23:59:59')"
            if has_time
            else ""
        )

        # 1. Core KPIs
        r_kpi = self._run_guarded(
            f"""
            SELECT
              SUM(CASE WHEN p.is_del = 0 AND p.correction_status = '11' THEN 1 ELSE 0 END) AS active_cnt,
              SUM(CASE WHEN p.is_del = 0 AND p.correction_status = '11'{new_time_cond}
                       THEN 1 ELSE 0 END) AS period_new,
              SUM(CASE WHEN p.is_del = 1{red_time_cond}
                       THEN 1 ELSE 0 END) AS period_reduced,
              SUM(CASE WHEN p.is_del = 0 AND p.correction_status = '11' AND p.inmates_type = 2 THEN 1 ELSE 0 END) AS key_manage_cnt,
              SUM(CASE WHEN p.is_del = 0 AND p.correction_status = '11' AND p.inmates_type = 3 THEN 1 ELSE 0 END) AS special_manage_cnt
            FROM t_sj_prisonerinfo p
            LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
            WHERE 1 = 1{org_where}
            """,
            params=params,
            traces=traces,
            title="查询在矫核心指标",
        )
        k = r_kpi.rows[0] if r_kpi.rows else {}
        active_cnt = int(k.get("active_cnt") or 0)
        period_new = int(k.get("period_new") or 0)
        period_reduced = int(k.get("period_reduced") or 0)
        key_manage_cnt = int(k.get("key_manage_cnt") or 0)

        # 2. Normalized jzlb distribution
        r_jzlb = self._run_guarded(
            f"""
            SELECT
              CASE
                WHEN p.jzlb IN ('01', '1', '管制') THEN '管制'
                WHEN p.jzlb IN ('02', '2', '缓刑') THEN '缓刑'
                WHEN p.jzlb IN ('03', '3', '假释') THEN '假释'
                WHEN p.jzlb IN ('04', '4', '暂予监外执行') THEN '暂予监外执行'
                WHEN p.jzlb IS NULL OR TRIM(p.jzlb) = '' THEN '未填写'
                ELSE '其他'
              END AS jzlb_norm,
              COUNT(*) AS cnt
            FROM t_sj_prisonerinfo p
            LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
            WHERE p.is_del = 0 AND p.correction_status = '11'{org_where}
            GROUP BY jzlb_norm
            ORDER BY cnt DESC
            """,
            params=params,
            traces=traces,
            title="查询归一化矫正类别分布",
        )
        jzlb_items = [
            {
                "name": str(r["jzlb_norm"]),
                "value": int(r["cnt"]),
                "percent": _pct(r["cnt"], active_cnt),
            }
            for r in r_jzlb.rows
        ]

        # 3. Charge TOP10
        r_charge = self._run_guarded(
            f"""
            SELECT
              COALESCE(d.name, p.charge, '未填写') AS charge_name,
              COUNT(*) AS cnt
            FROM t_sj_prisonerinfo p
            LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
            LEFT JOIN t_sj_terminal_dict d ON d.type = 'ZM' AND d.code = p.charge
            WHERE p.is_del = 0 AND p.correction_status = '11'{org_where}
            GROUP BY charge_name
            ORDER BY cnt DESC
            LIMIT 10
            """,
            params=params,
            traces=traces,
            title="查询在矫对象罪名 TOP10",
        )
        charge_items = [
            {
                "name": str(r["charge_name"]),
                "value": int(r["cnt"]),
                "percent": _pct(r["cnt"], active_cnt),
            }
            for r in r_charge.rows
        ]

        # 4. District / judicial office ranking
        r_org = self._run_guarded(
            f"""
            SELECT
              COALESCE(s.org_area, '未归属区') AS district_name,
              COALESCE(s.org_name, '未归属司法所') AS office_name,
              COUNT(*) AS active_cnt,
              SUM(CASE WHEN p.inmates_type = 2 THEN 1 ELSE 0 END) AS key_cnt
            FROM t_sj_prisonerinfo p
            LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
            WHERE p.is_del = 0 AND p.correction_status = '11'{org_where}
            GROUP BY district_name, office_name
            ORDER BY active_cnt DESC
            LIMIT 30
            """,
            params=params,
            traces=traces,
            title="查询区局与司法所在矫排名",
        )

        scope_label = org or "全市"
        title = (
            f"{scope_label}在矫对象人员画像与矫正类别分布"
            if theme_id == "portrait"
            else f"{scope_label}在矫概况和各区在矫排名"
        )
        top_charge = charge_items[0]["name"] if charge_items else "暂无"
        summary = (
            f"{scope_label}当前在矫对象共 {active_cnt} 人（周期内新增 {period_new} 人、减少 {period_reduced} 人），"
            f"其中重点/严格管理 {key_manage_cnt} 人；最高频罪名为「{top_charge}」。"
        )

        blocks: list[dict[str, Any]] = [
            {
                "type": "kpi_grid",
                "title": "核心在矫指标",
                "columns": 4,
                "items": [
                    {"label": "当前在矫", "value": _fmt_int(active_cnt), "unit": "人", "tone": "default"},
                    {"label": "周期新增", "value": _fmt_int(period_new), "unit": "人", "tone": "default"},
                    {"label": "周期减少", "value": _fmt_int(period_reduced), "unit": "人", "tone": "default"},
                    {"label": "重点/严格管理", "value": _fmt_int(key_manage_cnt), "unit": "人", "tone": "default"},
                ],
            },
            {
                "type": "donut",
                "title": "矫正类别分布（已做编码与中文归一化）",
                "center_label": "在矫总人数",
                "center_value": _fmt_int(active_cnt),
                "items": jzlb_items,
            },
            {
                "type": "bars",
                "title": "在矫对象罪名分布前 10 名",
                "items": charge_items,
            },
            {
                "type": "table",
                "title": "区局与司法所在矫排名",
                "columns": [
                    {"key": "district_name", "label": "所属区局", "align": "left"},
                    {"key": "office_name", "label": "司法所", "align": "left"},
                    {"key": "active_cnt", "label": "在矫人数", "align": "right"},
                    {"key": "key_cnt", "label": "重点管理", "align": "right"},
                ],
                "rows": r_org.rows,
            },
        ]

        return ResultCardPayload(
            title=title,
            scope_note=(
                "统计口径：当前在矫人数仅统计在管有效对象；周期新增按入矫/建档日期计，周期减少按实际结束或解除日期计；"
                "区局与司法所按档案归属补全，未关联区划的计入「未归属区」；罪名已统一映射为标准中文名称。"
            ),
            summary=summary,
            meta=[org or "广州市司法局", filters.time_label, "在矫业务台账（实时只读库）"],
            data_status="live",
            blocks=blocks,
            suggestions=[
                f"那{scope_label}日常监管情况呢？",
                f"查看{scope_label}定位预警概况",
                "本季度收解矫和执行地变更统计",
            ],
        )

    # ------------------------------------------------------------------
    # Live Theme 2: 收解矫与执行地变更
    # ------------------------------------------------------------------
    def _theme_change(self, filters: QueryFilters, traces: list[TraceItem]) -> ResultCardPayload:
        org = filters.org_name
        org_where = " AND s.org_area = :org_name" if org else ""
        has_time = bool(filters.start_date and filters.end_date)
        params: dict[str, Any] = {}
        if org:
            params["org_name"] = org
        if has_time:
            params["start_dt"] = f"{filters.start_date} 00:00:00"
            params["end_dt"] = f"{filters.end_date} 23:59:59"

        end_time_where = (
            " AND COALESCE(p.actual_end_time, p.end_time, p.update_time) >= :start_dt"
            " AND COALESCE(p.actual_end_time, p.end_time, p.update_time) <= :end_dt"
            if has_time
            else ""
        )
        apply_time_where = (
            " AND a.gmt_create >= :start_dt AND a.gmt_create <= :end_dt"
            if has_time
            else ""
        )
        place_time_where = (
            " AND c.create_time >= :start_dt AND c.create_time <= :end_dt"
            if has_time
            else ""
        )

        # 1. Released / transferred / terminated (MUST use is_del = 1)
        r_end = self._run_guarded(
            f"""
            SELECT
              CASE COALESCE(p.end_type, 'UNKNOWN')
                WHEN 'NORMAL_EXPIRE' THEN '正常期满解矫'
                WHEN 'TRANSFER' THEN '移出（执行地变更）'
                WHEN 'TERMINATE' THEN '终止矫正'
                ELSE COALESCE(p.end_type, '其他/未分类')
              END AS end_label,
              COALESCE(p.end_type, 'UNKNOWN') AS end_code,
              COUNT(*) AS cnt
            FROM t_sj_prisonerinfo p
            LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
            WHERE p.is_del = 1{org_where}{end_time_where}
            GROUP BY end_label, end_code
            ORDER BY cnt DESC
            """,
            params=params,
            traces=traces,
            title="查询已解矫/移出/终止人员统计（is_del=1）",
        )
        end_total = sum(int(r["cnt"]) for r in r_end.rows)
        end_map = {r["end_code"]: int(r["cnt"]) for r in r_end.rows}

        # 2. Status change applications (translate approval_status to Chinese)
        r_apply = self._run_guarded(
            f"""
            SELECT
              CASE a.apply_type
                WHEN 'TRANSFER' THEN '移出申请'
                WHEN 'SUSPEND' THEN '中止申请'
                WHEN 'TERMINATE' THEN '终止申请'
                ELSE COALESCE(a.apply_type, '其他')
              END AS apply_type_label,
              CASE COALESCE(a.approval_status, 'UNKNOWN')
                WHEN 'APPROVED' THEN '已审批通过'
                WHEN 'WITHDRAWN' THEN '已撤回'
                WHEN 'SOCIAL_PENDING' THEN '社矫待审批'
                WHEN 'SOCIAL_REJECTED' THEN '社矫已驳回'
                WHEN 'RECEIVE_PENDING' THEN '接收方待审批'
                WHEN 'RECEIVE_REJECTED' THEN '接收方已驳回'
                ELSE '其他状态'
              END AS approval_status,
              COUNT(*) AS cnt
            FROM t_sj_status_change_apply a
            LEFT JOIN t_sfdn_prisonerinfo s ON a.prisoner_id = s.prisonerinfo_id AND s.del = 0
            WHERE a.del = 0{org_where}{apply_time_where}
            GROUP BY apply_type_label, approval_status
            ORDER BY apply_type_label, cnt DESC
            """,
            params=params,
            traces=traces,
            title="查询状态变更申请分布",
        )
        apply_total = sum(int(r["cnt"]) for r in r_apply.rows)

        # 3. Supervise place changes
        r_place = self._run_guarded(
            f"""
            SELECT
              CASE COALESCE(c.change_scope, 'UNKNOWN')
                WHEN 'CITY_IN' THEN '市内跨区变更'
                WHEN 'PROVINCE_OUT' THEN '跨省变更'
                WHEN 'CITY_OUT' THEN '跨市变更'
                WHEN 'CITY_IN_DISTRICT' THEN '区内转所'
                ELSE '未分类'
              END AS scope_label,
              COUNT(*) AS cnt
            FROM t_sj_terminal_superviseplace_change c
            LEFT JOIN t_sfdn_prisonerinfo s ON c.prisonerinfo_id = s.prisonerinfo_id AND s.del = 0
            WHERE c.del = 0{org_where}{place_time_where}
            GROUP BY scope_label
            ORDER BY cnt DESC
            """,
            params=params,
            traces=traces,
            title="查询执行地变更范围分布",
        )
        place_total = sum(int(r["cnt"]) for r in r_place.rows)

        scope_label = org or "全市"
        summary = (
            f"{scope_label}统计周期（{filters.time_label}）内解矫/减少共 {end_total} 人（正常期满 {end_map.get('NORMAL_EXPIRE', 0)} 人、"
            f"移出 {end_map.get('TRANSFER', 0)} 人、终止 {end_map.get('TERMINATE', 0)} 人）；"
            f"有效状态变更申请 {apply_total} 笔，执行地变更记录 {place_total} 笔。"
        )

        blocks: list[dict[str, Any]] = [
            {
                "type": "kpi_grid",
                "title": "收解矫与变更核心指标",
                "columns": 4,
                "items": [
                    {"label": "周期解矫/减少", "value": _fmt_int(end_total), "unit": "人", "tone": "default"},
                    {"label": "正常期满解矫", "value": _fmt_int(end_map.get("NORMAL_EXPIRE", 0)), "unit": "人", "tone": "default"},
                    {"label": "移出人数", "value": _fmt_int(end_map.get("TRANSFER", 0)), "unit": "人", "tone": "default"},
                    {"label": "执行地变更", "value": _fmt_int(place_total), "unit": "笔", "tone": "default"},
                ],
            },
            {
                "type": "donut",
                "title": "解除/终止/移出原因分布",
                "center_label": "减少总人数",
                "center_value": _fmt_int(end_total),
                "items": [
                    {"name": r["end_label"], "value": int(r["cnt"]), "percent": _pct(r["cnt"], end_total)}
                    for r in r_end.rows
                ],
            },
            {
                "type": "bars",
                "title": "执行地变更类型分布（跨省 / 跨市 / 市内 / 区内）",
                "items": [
                    {"name": r["scope_label"], "value": int(r["cnt"]), "percent": _pct(r["cnt"], place_total)}
                    for r in r_place.rows
                ],
            },
            {
                "type": "table",
                "title": "状态变更申请审批明细统计",
                "columns": [
                    {"key": "apply_type_label", "label": "变更类型", "align": "left"},
                    {"key": "approval_status", "label": "审批状态", "align": "center"},
                    {"key": "cnt", "label": "申请笔数", "align": "right"},
                ],
                "rows": r_apply.rows,
            },
        ]

        return ResultCardPayload(
            title=f"{scope_label}收解矫与执行地变更统计",
            scope_note=(
                "统计口径：涵盖所选区划与周期内已解除、移出及终止矫正人员，按结束原因分类汇总；"
                "状态变更申请与执行地变更均按有效申请记录及申请时间统计。"
            ),
            summary=summary,
            meta=[org or "广州市司法局", filters.time_label, "收解矫与状态变更台账"],
            data_status="live",
            blocks=blocks,
            suggestions=["本月在矫概况和各区在矫排名", "本月日常监管、教育活动和电话报告统计"],
        )

    # ------------------------------------------------------------------
    # Live Theme 3: 日常监管
    # ------------------------------------------------------------------
    def _theme_supervision(self, filters: QueryFilters, traces: list[TraceItem]) -> ResultCardPayload:
        org = filters.org_name
        has_time = bool(filters.start_date and filters.end_date)
        params: dict[str, Any] = {}
        if org:
            params["org_name"] = org
        if has_time:
            params["start_dt"] = f"{filters.start_date} 00:00:00"
            params["end_dt"] = f"{filters.end_date} 23:59:59"
            params["start_date"] = filters.start_date
            params["end_date"] = filters.end_date

        org_join_on_pid = (
            " INNER JOIN t_sfdn_prisonerinfo s ON {col} = s.prisonerinfo_id AND s.del = 0 AND s.org_area = :org_name"
            if org
            else ""
        )

        def _time_cond(col_expr: str, date_only: bool = False) -> str:
            if not has_time:
                return ""
            if date_only:
                return f" AND {col_expr} >= :start_date AND {col_expr} <= :end_date"
            return f" AND {col_expr} >= :start_dt AND {col_expr} <= :end_dt"

        # 1. Community service & focused education
        comm_org_join = (
            " LEFT JOIN t_sfdn_prisonerinfo s ON uc.prisonerinfo_id = s.prisonerinfo_id AND s.del = 0"
            if org
            else ""
        )
        comm_org_where = " AND s.org_area = :org_name" if org else ""
        r_comm = self._run_guarded(
            f"""
            SELECT
              CASE t.type
                WHEN 1 THEN '社区服务(公益活动)'
                WHEN 2 THEN '集中教育'
                ELSE '其他活动'
              END AS task_type,
              COUNT(DISTINCT t.id) AS task_cnt,
              COUNT(uc.prisonerinfo_id) AS assign_cnt,
              SUM(CASE WHEN uc.is_get IN (1, 2) THEN 1 ELSE 0 END) AS joined_cnt
            FROM t_sj_community_task t
            LEFT JOIN t_sj_user_community uc ON t.id = uc.task_id{comm_org_join}
            WHERE 1 = 1{comm_org_where}{_time_cond('COALESCE(t.task_time, t.create_time)')}
            GROUP BY t.type
            """,
            params=params,
            traces=traces,
            title="查询公益活动与集中教育任务统计",
        )

        # 2. Core supervision records overview (each table filtered by its exact soft-delete, org_name & time range)
        outbound_org_cond = (
            " AND EXISTS (SELECT 1 FROM t_sfdn_prisonerinfo s WHERE s.org_code = o.dept_code AND s.del = 0 AND s.org_area = :org_name)"
            if org
            else ""
        )
        r_ops = self._run_guarded(
            f"""
            SELECT
              (SELECT COUNT(*) FROM t_sj_visit_report v{org_join_on_pid.format(col='v.prisoner_id')}
               WHERE v.isDel = 0{_time_cond('COALESCE(v.record_time, v.create_time)')}) AS visit_cnt,
              (SELECT COUNT(*) FROM t_sj_face_report f{org_join_on_pid.format(col='f.report_user_id')}
               WHERE f.isDel = 0{_time_cond('COALESCE(f.record_time, f.create_time)')}) AS face_report_cnt,
              (SELECT COUNT(*) FROM t_sj_talk_record tk{org_join_on_pid.format(col='tk.prisoner_id')}
               WHERE tk.id_delete = 0{_time_cond('COALESCE(tk.talk_time, tk.record_time, tk.create_time)')}) AS talk_cnt,
              (SELECT COUNT(*) FROM t_sj_think_record th{org_join_on_pid.format(col='th.prisoner_id')}
               WHERE th.id_delete = 0{_time_cond('COALESCE(th.record_time, th.create_time)')}) AS think_cnt,
              (SELECT COUNT(*) FROM t_sj_psychological_counseling_report pc{org_join_on_pid.format(col='pc.prisoner_id')}
               WHERE pc.del = 0{_time_cond('pc.create_time')}) AS psych_report_cnt,
              (SELECT COUNT(*) FROM t_sj_heart_report hr{org_join_on_pid.format(col='hr.report_user_id')}
               WHERE hr.isDel = 0{_time_cond('COALESCE(hr.record_time, hr.create_time)')}) AS heart_cnt,
              (SELECT COUNT(*) FROM t_sj_telephone_report_summary ts{org_join_on_pid.format(col='ts.prisonerinfo_id')}
               WHERE ts.is_del = 0{_time_cond('COALESCE(ts.start_time, ts.create_time)', date_only=True)}) AS tel_summary_cnt,
              (SELECT COUNT(*) FROM t_sj_outbound_personal o
               WHERE o.type = 0{outbound_org_cond}{_time_cond('o.outbound_date', date_only=True)}) AS outbound_prisoner_cnt,
              (SELECT COUNT(*) FROM t_sj_random_check_member rc{org_join_on_pid.format(col='rc.prisoner_id')}
               WHERE 1 = 1{_time_cond('COALESCE(rc.start_time, rc.create_time)')}) AS random_check_cnt
            """,
            params=params,
            traces=traces,
            title="查询日常监管核心业务总览",
        )
        ops = r_ops.rows[0] if r_ops.rows else {}

        # 3. Leave records (escaped reserved word `delete`)
        r_leave = self._run_guarded(
            f"""
            SELECT
              CASE WHEN lr.leave_type = '' OR lr.leave_type IS NULL THEN '未分类' ELSE lr.leave_type END AS leave_type_norm,
              CASE lr.leave_status WHEN 1 THEN '请假中' WHEN 2 THEN '已销假' ELSE '未知' END AS leave_state,
              COUNT(*) AS cnt
            FROM t_sj_leave_record lr{org_join_on_pid.format(col='lr.prisoner_id')}
            WHERE lr.`delete` = 0 AND lr.status = 0{_time_cond('COALESCE(lr.start_time, lr.record_time, lr.create_time)')}
            GROUP BY leave_type_norm, leave_state
            ORDER BY cnt DESC
            """,
            params=params,
            traces=traces,
            title="查询请假外出统计",
        )
        leave_total = sum(int(r["cnt"]) for r in r_leave.rows)
        task_total = sum(int(r["task_cnt"]) for r in r_comm.rows)

        scope_label = org or "全市"
        summary = (
            f"{scope_label}统计周期（{filters.time_label}）内日常监管台账共记录公益活动与集中教育 {task_total} 场、"
            f"实地走访 {ops.get('visit_cnt', 0)} 次、当面报告 {ops.get('face_report_cnt', 0)} 次、"
            f"个别谈话 {ops.get('talk_cnt', 0)} 次、心理咨询报告 {ops.get('psych_report_cnt', 0)} 份、"
            f"电话报告周期汇总 {ops.get('tel_summary_cnt', 0)} 条、外呼提醒 {ops.get('outbound_prisoner_cnt', 0)} 次、"
            f"请假外出 {leave_total} 笔。"
        )

        bar_items = [
            {"name": "电话报告汇总", "value": int(ops.get("tel_summary_cnt") or 0)},
            {"name": "心理咨询报告", "value": int(ops.get("psych_report_cnt") or 0)},
            {"name": "外呼提醒(对象)", "value": int(ops.get("outbound_prisoner_cnt") or 0)},
            {"name": "当面报告", "value": int(ops.get("face_report_cnt") or 0)},
            {"name": "实地走访", "value": int(ops.get("visit_cnt") or 0)},
            {"name": "个别谈话", "value": int(ops.get("talk_cnt") or 0)},
            {"name": "请假外出", "value": leave_total},
            {"name": "抽查定位名单", "value": int(ops.get("random_check_cnt") or 0)},
            {"name": "思想汇报", "value": int(ops.get("think_cnt") or 0)},
            {"name": "心理矫治", "value": int(ops.get("heart_cnt") or 0)},
        ]
        # Strict descending sort by value
        bar_items.sort(key=lambda it: it["value"], reverse=True)
        max_bar = sum(it["value"] for it in bar_items) or 1
        for it in bar_items:
            it["percent"] = _pct(it["value"], max_bar)

        blocks: list[dict[str, Any]] = [
            {
                "type": "kpi_grid",
                "title": "日常监管核心 8 项指标",
                "columns": 4,
                "items": [
                    {"label": "公益/集中教育", "value": _fmt_int(task_total), "unit": "场", "tone": "default"},
                    {"label": "实地走访", "value": _fmt_int(ops.get("visit_cnt")), "unit": "次", "tone": "default"},
                    {"label": "当面报告", "value": _fmt_int(ops.get("face_report_cnt")), "unit": "次", "tone": "default"},
                    {"label": "个别谈话", "value": _fmt_int(ops.get("talk_cnt")), "unit": "次", "tone": "default"},
                    {"label": "心理咨询报告", "value": _fmt_int(ops.get("psych_report_cnt")), "unit": "份", "tone": "default"},
                    {"label": "电话报告汇总", "value": _fmt_int(ops.get("tel_summary_cnt")), "unit": "条", "tone": "default"},
                    {"label": "外呼提醒(对象)", "value": _fmt_int(ops.get("outbound_prisoner_cnt")), "unit": "次", "tone": "default"},
                    {"label": "请假外出", "value": _fmt_int(leave_total), "unit": "笔", "tone": "default"},
                ],
            },
            {
                "type": "table",
                "title": "公益活动与集中教育开展及参与情况",
                "columns": [
                    {"key": "task_type", "label": "活动类型", "align": "left"},
                    {"key": "task_cnt", "label": "开展场次", "align": "right"},
                    {"key": "assign_cnt", "label": "指派人次", "align": "right"},
                    {"key": "joined_cnt", "label": "确认/领取人次", "align": "right"},
                ],
                "rows": r_comm.rows,
            },
            {
                "type": "bars",
                "title": "日常监管业务量分布",
                "items": bar_items,
            },
            {
                "type": "table",
                "title": "请假外出分类统计",
                "columns": [
                    {"key": "leave_type_norm", "label": "外出类别", "align": "left"},
                    {"key": "leave_state", "label": "请假状态", "align": "center"},
                    {"key": "cnt", "label": "记录数", "align": "right"},
                ],
                "rows": r_leave.rows,
            },
        ]

        return ResultCardPayload(
            title=f"{scope_label}日常监管、教育活动与请假统计",
            scope_note=(
                "统计口径：仅计入所选区划与统计周期内有效且未撤销的日常监管记录，"
                "覆盖公益活动与集中教育、实地走访、当面报告、个别谈话、心理测评矫治、电话报告、外呼提醒、随机抽查及请假外出；"
                "当前业务库暂未接入独立声纹签到数据，声纹核验未纳入本统计。"
            ),
            summary=summary,
            meta=[filters.org_name or "广州市司法局", filters.time_label, "日常监管业务台账"],
            data_status="live",
            notice="提示：当前业务库不含独立声纹签到数据，以上为已接入的 10 项日常监管实时统计。",
            blocks=blocks,
            suggestions=["本月定位预警概况和各区定位明细", "本季度收解矫和执行地变更统计"],
        )

    # ------------------------------------------------------------------
    # Live Theme 4: 定位与预警（支持全市/区级 + 个人级 + 重名消歧 + 查无此人）
    # ------------------------------------------------------------------
    def _theme_location(self, filters: QueryFilters, traces: list[TraceItem]) -> ResultCardPayload:
        if filters.person_name or filters.person_code:
            return self._theme_location_person(filters, traces)
        return self._theme_location_summary(filters, traces)

    def _lookup_person_candidates(
        self,
        person_name: str | None,
        person_code: str | None,
        traces: list[TraceItem],
    ) -> list[dict[str, Any]]:
        if person_code:
            res = self._run_guarded(
                """
                SELECT p.id, p.SQJZRYBH, p.real_name, p.is_del, p.correction_status,
                       COALESCE(s.org_area, '未归属区') AS district_name,
                       COALESCE(s.org_name, '未归属司法所') AS office_name
                FROM t_sj_prisonerinfo p
                LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
                WHERE p.SQJZRYBH = :code
                LIMIT 10
                """,
                params={"code": person_code},
                traces=traces,
                title=f"按编号检索矫正对象（{person_code}）",
            )
            return res.rows

        res = self._run_guarded(
            """
            SELECT p.id, p.SQJZRYBH, p.real_name, p.is_del, p.correction_status,
                   COALESCE(s.org_area, '未归属区') AS district_name,
                   COALESCE(s.org_name, '未归属司法所') AS office_name
            FROM t_sj_prisonerinfo p
            LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
            WHERE p.real_name = :exact_name OR p.real_name LIKE :like_name
            LIMIT 10
            """,
            params={"exact_name": person_name, "like_name": f"%{person_name}%"},
            traces=traces,
            title=f"按姓名检索矫正对象（{self._fmt_name(person_name)}）",
        )
        rows = res.rows
        # Prefer exact name matches whenever present so fuzzy suffix records don't pollute disambiguation
        if person_name:
            exact_rows = [r for r in rows if str(r.get("real_name") or "").strip() == person_name]
            if exact_rows:
                return exact_rows
        return rows

    def _theme_location_person(self, filters: QueryFilters, traces: list[TraceItem]) -> ResultCardPayload:
        target_display = filters.person_code or filters.person_name or ""
        candidates = self._lookup_person_candidates(filters.person_name, filters.person_code, traces)

        # Case 1: Not found -> explicit notice, NEVER fall back to citywide!
        if not candidates:
            return ResultCardPayload(
                title=f"未检索到矫正对象「{target_display}」",
                scope_note="已按姓名与社区矫正人员编号在矫正对象档案中完成精确与模糊检索，未匹配到对应记录；为防止误导，未回退全市汇总。",
                summary=f"未在业务库中找到与「{target_display}」匹配的社区矫正对象，请核对姓名或输入完整社区矫正人员编号重试。",
                meta=["个人定位检索", filters.time_label, "矫正对象档案"],
                data_status="live",
                notice=f"查无此人：未检索到「{target_display}」的矫正档案与定位记录。",
                blocks=[],
                suggestions=["本月定位预警概况和各区定位明细", "本月在矫概况和各区在矫排名"],
            )

        # Case 2: Multiple matches -> homonym disambiguation options!
        if len(candidates) > 1:
            options = [
                DisambiguationOption(
                    label=f"{self._fmt_name(c.get('real_name'))}（{self._fmt_code(c.get('SQJZRYBH'))} · {c.get('district_name', '未归属区')}）",
                    prompt=f"查询编号 {c.get('SQJZRYBH')} 的日常定位情况和打卡明细",
                )
                for c in candidates
            ]
            mask_note = "（姓名与编号已脱敏展示）" if self.db.settings.mask_pii else ""
            return ResultCardPayload(
                title=f"检索到 {len(candidates)} 位匹配「{target_display}」的矫正对象",
                scope_note=f"存在重名或多位相似记录，请从下方选择具体编号进行精准查询{mask_note}。",
                summary=f"共匹配到 {len(candidates)} 位候选对象，请点击下方对应选项查看其个人定位与打卡明细。",
                meta=["重名消歧", filters.time_label, "矫正对象档案"],
                data_status="live",
                notice="检测到重名对象，请选择具体编号后再查询个人定位明细。",
                disambiguation_options=options,
                blocks=[],
                suggestions=[opt.prompt for opt in options[:3]],
            )

        # Case 3: Single exact match -> query personal daily check-in records
        person = candidates[0]
        pid = person["id"]
        disp_nm = self._fmt_name(person.get("real_name"))
        disp_bh = self._fmt_code(person.get("SQJZRYBH"))
        district = person.get("district_name") or "未归属区"
        office = person.get("office_name") or "未归属司法所"

        r_days = self._run_guarded(
            """
            SELECT
              time AS check_date,
              submit,
              out_time,
              out_city,
              index_0_submit,
              index_1_submit,
              index_2_submit
            FROM t_sj_localinfo_check
            WHERE prisonerinfo_id = :pid
              AND time >= :start_date
              AND time <= :end_date
            ORDER BY time DESC
            LIMIT 31
            """,
            params={
                "pid": pid,
                "start_date": filters.start_date or "2026-11-22",
                "end_date": filters.end_date or self.get_data_as_of(),
            },
            traces=traces,
            title="查询个人每日定位打卡汇总",
        )

        # If requested date window had 0 rows, query latest 15 days and explicitly disclose the fallback!
        rows_raw = r_days.rows
        used_fallback_recent = False
        if not rows_raw:
            r_latest = self._run_guarded(
                """
                SELECT
                  time AS check_date,
                  submit,
                  out_time,
                  out_city,
                  index_0_submit,
                  index_1_submit,
                  index_2_submit
                FROM t_sj_localinfo_check
                WHERE prisonerinfo_id = :pid
                ORDER BY time DESC
                LIMIT 15
                """,
                params={"pid": pid},
                traces=traces,
                title="查询个人最近 15 天定位打卡记录",
            )
            rows_raw = r_latest.rows
            used_fallback_recent = True

        total_days = len(rows_raw)
        full_days = sum(1 for r in rows_raw if int(r.get("submit") or 0) == 1)
        missing_days = sum(1 for r in rows_raw if int(r.get("submit") or 0) == 0)
        overtime_days = sum(1 for r in rows_raw if int(r.get("out_time") or 0) == 1)
        out_city_days = sum(1 for r in rows_raw if int(r.get("out_city") or 0) == 1)

        table_rows = []
        for r in rows_raw:
            if int(r.get("out_city") or 0) == 1:
                status_text = "越界"
            elif int(r.get("out_time") or 0) == 1:
                status_text = "超时"
            elif int(r.get("submit") or 0) == 0:
                status_text = "缺卡"
            else:
                status_text = "正常"
            slots = f"{int(r.get('index_0_submit') or 0)}/{int(r.get('index_1_submit') or 0)}/{int(r.get('index_2_submit') or 0)}"
            table_rows.append(
                {
                    "check_date": r.get("check_date"),
                    "slots": slots,
                    "status": status_text,
                }
            )

        fallback_notice: str | None = None
        if used_fallback_recent:
            if total_days > 0:
                newest_d = str(rows_raw[0].get("check_date") or "")[:10]
                oldest_d = str(rows_raw[-1].get("check_date") or "")[:10]
                fallback_notice = (
                    f"指定周期（{filters.time_label}）内无定位打卡记录，以下展示该对象最近有记录的 {total_days} 天"
                    f"（{oldest_d} 至 {newest_d}）。"
                )
                summary = (
                    f"对象 {disp_nm}（{disp_bh} · {district}/{office}）在指定周期（{filters.time_label}）内无定位打卡记录；"
                    f"以下展示其最近有记录的 {total_days} 天（{oldest_d} 至 {newest_d}）："
                    f"全达标 {full_days} 天、缺卡 {missing_days} 天、超时 {overtime_days} 天、市越界 {out_city_days} 天。"
                )
                table_title = f"个人最近有记录的 {total_days} 天定位打卡明细"
            else:
                fallback_notice = f"指定周期（{filters.time_label}）及历史台账中均未检索到该对象的定位打卡记录。"
                summary = (
                    f"对象 {disp_nm}（{disp_bh} · {district}/{office}）在指定周期（{filters.time_label}）"
                    "及历史定位台账中均暂无打卡记录。"
                )
                table_title = "个人每日定位打卡明细"
        else:
            summary = (
                f"对象 {disp_nm}（{disp_bh} · {district}/{office}）统计周期（{filters.time_label}）内共检索到 {total_days} 天定位汇总："
                f"全达标 {full_days} 天、缺卡 {missing_days} 天、超时 {overtime_days} 天、市越界 {out_city_days} 天。"
            )
            table_title = f"个人每日定位打卡明细（{filters.time_label}）"

        blocks: list[dict[str, Any]] = [
            {
                "type": "kpi_grid",
                "title": "个人定位打卡概况",
                "columns": 4,
                "items": [
                    {"label": "统计天数", "value": _fmt_int(total_days), "unit": "天", "tone": "default"},
                    {"label": "缺卡天数", "value": _fmt_int(missing_days), "unit": "天", "tone": "danger" if missing_days else "default"},
                    {"label": "超时天数", "value": _fmt_int(overtime_days), "unit": "天", "tone": "warning" if overtime_days else "default"},
                    {"label": "越界天数", "value": _fmt_int(out_city_days), "unit": "天", "tone": "danger" if out_city_days else "default"},
                ],
            },
            {
                "type": "table",
                "title": table_title,
                "columns": [
                    {"key": "check_date", "label": "日期", "align": "left"},
                    {"key": "slots", "label": "三时段提交(早/中/晚)", "align": "center"},
                    {"key": "status", "label": "当日状态", "align": "center", "render": "pill"},
                ],
                "rows": table_rows,
            },
        ]

        pii_note = "个人姓名与编号已按合规策略脱敏展示。" if self.db.settings.mask_pii else "展示该对象统计周期内每日打卡状态。"
        return ResultCardPayload(
            title=f"{disp_nm}（{district}）日常定位与打卡明细",
            scope_note=f"统计口径：按每日三时段定位打卡汇总记录统计达标、缺卡、超时及市越界状态；{pii_note}",
            summary=summary,
            meta=[f"{district} · {office}", filters.time_label, "个人定位打卡台账"],
            data_status="live",
            notice=fallback_notice,
            blocks=blocks,
            suggestions=["本月定位预警概况和各区定位明细", "查询该对象的矫正方案"],
        )

    def _theme_location_summary(self, filters: QueryFilters, traces: list[TraceItem]) -> ResultCardPayload:
        org = filters.org_name
        org_where = " AND s.org_area = :org_name" if org else ""
        params: dict[str, Any] = {}
        if org:
            params["org_name"] = org

        # 1. Monthly trend & 3-slot submission rates from t_sj_localinfo_check
        r_month = self._run_guarded(
            f"""
            SELECT
              DATE_FORMAT(c.time, '%Y-%m') AS stat_month,
              COUNT(*) AS check_days,
              SUM(CASE WHEN c.submit = 1 THEN 1 ELSE 0 END) AS full_submit_days,
              SUM(CASE WHEN c.submit = 0 THEN 1 ELSE 0 END) AS missing_days,
              SUM(CASE WHEN c.out_time = 1 THEN 1 ELSE 0 END) AS overtime_days,
              SUM(CASE WHEN c.out_city = 1 THEN 1 ELSE 0 END) AS out_city_days,
              SUM(CASE WHEN c.index_0_submit = 1 THEN 1 ELSE 0 END) AS slot0_cnt,
              SUM(CASE WHEN c.index_1_submit = 1 THEN 1 ELSE 0 END) AS slot1_cnt,
              SUM(CASE WHEN c.index_2_submit = 1 THEN 1 ELSE 0 END) AS slot2_cnt
            FROM t_sj_localinfo_check c
            LEFT JOIN t_sfdn_prisonerinfo s ON c.prisonerinfo_id = s.prisonerinfo_id AND s.del = 0
            WHERE c.status = 0{org_where}
            GROUP BY stat_month
            ORDER BY stat_month DESC
            LIMIT 12
            """,
            params=params,
            traces=traces,
            title="查询月度定位汇总与三时段提交率",
        )

        latest = r_month.rows[0] if r_month.rows else {}
        target_month = (
            str(latest["stat_month"])
            if latest.get("stat_month")
            else (filters.end_date[:7] if filters.end_date else self.get_data_as_of()[:7])
        )

        # 2. District breakdown aligned to the EXACT same month as KPI card
        dist_params = dict(params)
        dist_params["stat_month"] = target_month
        r_dist = self._run_guarded(
            f"""
            SELECT
              COALESCE(s.org_area, '未归属区') AS district_name,
              COUNT(*) AS check_days,
              SUM(CASE WHEN c.submit = 0 THEN 1 ELSE 0 END) AS missing_days,
              SUM(CASE WHEN c.out_time = 1 THEN 1 ELSE 0 END) AS overtime_days,
              SUM(CASE WHEN c.out_city = 1 THEN 1 ELSE 0 END) AS out_city_days
            FROM t_sj_localinfo_check c
            LEFT JOIN t_sfdn_prisonerinfo s ON c.prisonerinfo_id = s.prisonerinfo_id AND s.del = 0
            WHERE c.status = 0 AND DATE_FORMAT(c.time, '%Y-%m') = :stat_month{org_where}
            GROUP BY district_name
            ORDER BY check_days DESC
            LIMIT 20
            """,
            params=dist_params,
            traces=traces,
            title=f"查询各区定位异常汇总（{target_month}）",
        )

        # 3. Overstep tasks & approvals
        r_over = self._run_guarded(
            """
            SELECT
              (SELECT COUNT(*) FROM t_sj_localinfo_task WHERE del = 0) AS base_station_tasks,
              (SELECT COUNT(*) FROM t_sj_overstep_approval WHERE deleted = 0) AS overstep_approvals
            """,
            traces=traces,
            title="查询基站越界待办与越界审批统计",
        )
        over = r_over.rows[0] if r_over.rows else {}

        latest_month = target_month
        check_days = int(latest.get("check_days") or 0)
        missing_days = int(latest.get("missing_days") or 0)
        overtime_days = int(latest.get("overtime_days") or 0)
        out_city_days = int(latest.get("out_city_days") or 0)

        slot_rows = [
            {
                "slot": "时段 1（早间定位）",
                "submitted": int(latest.get("slot0_cnt") or 0),
                "total": check_days,
                "rate": f"{_pct(latest.get('slot0_cnt') or 0, check_days)}%",
            },
            {
                "slot": "时段 2（午间定位）",
                "submitted": int(latest.get("slot1_cnt") or 0),
                "total": check_days,
                "rate": f"{_pct(latest.get('slot1_cnt') or 0, check_days)}%",
            },
            {
                "slot": "时段 3（晚间定位）",
                "submitted": int(latest.get("slot2_cnt") or 0),
                "total": check_days,
                "rate": f"{_pct(latest.get('slot2_cnt') or 0, check_days)}%",
            },
        ]

        scope_label = org or "全市"
        summary = (
            f"{scope_label}最近统计月（{latest_month}）共监测定位 {check_days} 人天，"
            f"缺卡 {missing_days} 人天、超时 {overtime_days} 人天、市越界 {out_city_days} 人天；"
            f"全市累计基站越界待佐证任务 {over.get('base_station_tasks', 0)} 条，越界申诉审批 {over.get('overstep_approvals', 0)} 条。"
        )

        blocks: list[dict[str, Any]] = [
            {
                "type": "kpi_grid",
                "title": f"定位预警核心指标（{latest_month}）",
                "columns": 5,
                "items": [
                    {"label": "监测人天", "value": _fmt_int(check_days), "unit": "人天", "tone": "default"},
                    {"label": "缺卡人天", "value": _fmt_int(missing_days), "unit": "人天", "tone": "danger" if missing_days else "default"},
                    {"label": "超时人天", "value": _fmt_int(overtime_days), "unit": "人天", "tone": "warning" if overtime_days else "default"},
                    {"label": "市越界人天", "value": _fmt_int(out_city_days), "unit": "人天", "tone": "danger" if out_city_days else "default"},
                    {"label": "基站越界待办(累计)", "value": _fmt_int(over.get("base_station_tasks")), "unit": "条", "tone": "warning"},
                ],
            },
            {
                "type": "table",
                "title": f"三时段定位提交率（{latest_month}）",
                "columns": [
                    {"key": "slot", "label": "定位时段", "align": "left"},
                    {"key": "submitted", "label": "已提交人天", "align": "right"},
                    {"key": "total", "label": "应打卡人天", "align": "right"},
                    {"key": "rate", "label": "提交率", "align": "right"},
                ],
                "rows": slot_rows,
            },
            {
                "type": "table",
                "title": f"各区定位异常明细汇总（{latest_month}）",
                "columns": [
                    {"key": "district_name", "label": "所属区局", "align": "left"},
                    {"key": "check_days", "label": "监测人天", "align": "right"},
                    {"key": "missing_days", "label": "缺卡人天", "align": "right"},
                    {"key": "overtime_days", "label": "超时人天", "align": "right"},
                    {"key": "out_city_days", "label": "市越界人天", "align": "right"},
                ],
                "rows": r_dist.rows,
            },
        ]

        return ResultCardPayload(
            title=f"{scope_label}定位预警概况与各区定位明细",
            scope_note=(
                f"统计口径：监测人天、三时段提交率及各区异常明细均按 {latest_month} 在矫对象每日定位汇总口径统计；"
                "基站越界待佐证与越界申诉审批统计当前有效在办及累计审批台账。"
            ),
            summary=summary,
            meta=[org or "广州市司法局", str(latest_month), "定位与越界监管台账"],
            data_status="live",
            blocks=blocks,
            suggestions=[
                "本月在矫概况和各区在矫排名",
                "本月日常监管、教育活动和电话报告统计",
                "按月统计近6个月定位缺卡和越界趋势",
            ],
        )

    # ------------------------------------------------------------------
    # Pending / Partial Themes: 调查评估 / 矫正方案 / 危险性评估 / 指标分布
    # ------------------------------------------------------------------
    def _theme_investigation(self, filters: QueryFilters) -> ResultCardPayload:
        scope_label = filters.org_name or "全市"
        return ResultCardPayload(
            title=f"{scope_label}调查评估概况与委托来源",
            scope_note="当前业务库尚未接入审前调查评估专题数据，待正式数据源接入后自动开启实时统计。",
            summary="当前业务库尚未接入审前调查评估源数据，暂无法输出实时委托次数、按期完成率与建议适用统计；待数据源同步完成后将自动切换为实时查询。",
            meta=[filters.org_name or "广州市司法局", filters.time_label, "调查评估（待接入源表）"],
            data_status="pending_source",
            notice="当前缺少审前调查评估业务数据，结果以待接入状态如实展示。",
            blocks=[
                {
                    "type": "kpi_grid",
                    "title": "调查评估核心指标（待接入源表）",
                    "columns": 4,
                    "items": [
                        {"label": "接收委托", "value": "--", "unit": "件", "tone": "default"},
                        {"label": "按期完成", "value": "--", "unit": "件", "tone": "default"},
                        {"label": "建议适用社矫", "value": "--", "unit": "件", "tone": "default"},
                        {"label": "建议不适用", "value": "--", "unit": "件", "tone": "default"},
                    ],
                },
                {
                    "type": "accordion",
                    "title": "待接入数据源清单",
                    "items": [
                        {
                            "header": "审前调查评估台账与委托机关明细（待产品确认）",
                            "badge": "待接入",
                            "badge_tone": "warning",
                            "fields": [
                                {"label": "所需字段", "value": "委托机关、委托日期、评估完成日期、评估意见（适宜/不适宜）"},
                                {"label": "当前状态", "value": "业务库暂无有效调查评估记录"},
                            ],
                        }
                    ],
                },
            ],
            suggestions=["本月在矫概况和各区在矫排名", "本月危险性评估次数、风险等级和评估报告"],
        )

    def _theme_plan(self, filters: QueryFilters, traces: list[TraceItem]) -> ResultCardPayload:
        if filters.person_name or filters.person_code:
            candidates = self._lookup_person_candidates(filters.person_name, filters.person_code, traces)
            target_display = filters.person_code or filters.person_name or ""
            if not candidates:
                return ResultCardPayload(
                    title=f"未检索到矫正对象「{target_display}」",
                    scope_note="已在矫正对象档案中检索该对象，未找到匹配记录。",
                    summary=f"未在业务库中找到与「{target_display}」匹配的社区矫正对象，无法查询其矫正方案。",
                    meta=["个人矫正方案检索", filters.time_label, "矫正对象档案"],
                    data_status="live",
                    notice=f"查无此人：未检索到「{target_display}」的档案记录。",
                    blocks=[],
                )
            if len(candidates) > 1:
                options = [
                    DisambiguationOption(
                        label=f"{self._fmt_name(c.get('real_name'))}（{self._fmt_code(c.get('SQJZRYBH'))} · {c.get('district_name', '未归属区')}）",
                        prompt=f"查询编号 {c.get('SQJZRYBH')} 的矫正方案",
                    )
                    for c in candidates
                ]
                return ResultCardPayload(
                    title=f"检索到 {len(candidates)} 位匹配「{target_display}」的对象",
                    scope_note="检测到重名对象，请选择具体编号查看矫正方案状态。",
                    summary=f"存在 {len(candidates)} 位候选对象，请点击下方选项精确查询。",
                    meta=["重名消歧", filters.time_label, "矫正对象档案"],
                    data_status="live",
                    notice="检测到重名对象，请先选择具体编号。",
                    disambiguation_options=options,
                    blocks=[],
                )

            p = candidates[0]
            person_label = f"{self._fmt_name(p.get('real_name'))}（{self._fmt_code(p.get('SQJZRYBH'))}）"
            return ResultCardPayload(
                title=f"{person_label} 的矫正方案",
                scope_note="已核实该矫正对象在册，但当前业务库尚未接入完整矫正方案正文与执行明细台账。",
                summary=f"已定位到对象 {person_label}（{p.get('district_name', '未归属区')}），但当前业务库缺少完整矫正方案正文与执行明细。",
                meta=[p.get("district_name") or "未归属区", filters.time_label, "矫正方案（待接入源表）"],
                data_status="pending_source",
                notice="当前矫正方案明细数据源尚未正式接入，暂展示对象归属与接入状态。",
                blocks=[
                    {
                        "type": "accordion",
                        "title": "矫正方案台账状态",
                        "items": [
                            {
                                "header": f"{person_label} · 个性化矫正方案（待源表接入）",
                                "badge": "待接入",
                                "badge_tone": "warning",
                                "fields": [
                                    {"label": "所属区局", "value": str(p.get("district_name") or "未归属区")},
                                    {"label": "所属司法所", "value": str(p.get("office_name") or "未归属司法所")},
                                    {"label": "接入说明", "value": "待产品确认矫正方案正式同步源后开放完整方案明细"},
                                ],
                            }
                        ],
                    }
                ],
                suggestions=[f"查询编号 {p.get('SQJZRYBH')} 的日常定位情况和打卡明细"],
            )

        scope_label = filters.org_name or "全市"
        return ResultCardPayload(
            title=f"{scope_label}矫正方案执行概况",
            scope_note="当前业务库矫正方案明细数据尚未完整接入，待数据源确认后自动开启实时统计。",
            summary="当前业务库尚未接入完整矫正方案台账，暂无法统计全量方案制定率与复核明细；待数据源确认接入后即可实时查看。",
            meta=[filters.org_name or "广州市司法局", filters.time_label, "矫正方案（待接入源表）"],
            data_status="pending_source",
            notice="当前矫正方案明细数据尚未完整接入，等待产品确认正式数据源。",
            blocks=[
                {
                    "type": "accordion",
                    "title": "矫正方案数据源接入说明",
                    "items": [
                        {
                            "header": "个性化矫正方案台账（待接入）",
                            "badge": "待接入",
                            "badge_tone": "warning",
                            "fields": [
                                {"label": "当前状态", "value": "尚未覆盖全部在矫对象的正式方案明细"},
                                {"label": "接入后支持", "value": "方案编号、生效日期、监管/教育帮扶措施、动态复核记录"},
                            ],
                        }
                    ],
                }
            ],
            suggestions=["本月在矫概况和各区在矫排名", "本月日常监管、教育活动和电话报告统计"],
        )

    def _theme_risk(self, filters: QueryFilters, traces: list[TraceItem]) -> ResultCardPayload:
        org = filters.org_name
        org_where = " AND s.org_area = :org_name" if org else ""
        params: dict[str, Any] = {"org_name": org} if org else {}

        r_risk = self._run_guarded(
            f"""
            SELECT
              CASE p.risk_level_code
                WHEN 1 THEN '高风险'
                WHEN 2 THEN '中风险'
                WHEN 3 THEN '低风险'
                ELSE '未评估/空值'
              END AS risk_label,
              COUNT(*) AS cnt
            FROM t_sj_prisonerinfo p
            LEFT JOIN t_sfdn_prisonerinfo s ON p.id = s.prisonerinfo_id AND s.del = 0
            WHERE 1 = 1{org_where}
            GROUP BY risk_label
            ORDER BY cnt DESC
            """,
            params=params,
            traces=traces,
            title="查询主档表风险等级分布（risk_level_code）",
        )

        r_tags = self._run_guarded(
            """
            SELECT tag_group_name, tag_name, COUNT(*) AS cnt
            FROM correction_person_tag_relation
            WHERE deleted = 0
            GROUP BY tag_group_name, tag_name
            ORDER BY cnt DESC
            LIMIT 20
            """,
            traces=traces,
            title="查询画像风险与综合表现标签",
        )

        assessed_items = [r for r in r_risk.rows if r["risk_label"] != "未评估/空值"]
        assessed_total = sum(int(r["cnt"]) for r in assessed_items)
        all_total = sum(int(r["cnt"]) for r in r_risk.rows)
        high_cnt = sum(int(r["cnt"]) for r in assessed_items if r["risk_label"] == "高风险")
        mid_cnt = sum(int(r["cnt"]) for r in assessed_items if r["risk_label"] == "中风险")
        low_cnt = sum(int(r["cnt"]) for r in assessed_items if r["risk_label"] == "低风险")

        scope_label = org or "全市"
        summary = (
            f"{scope_label}档案中已标注风险等级对象共 {assessed_total} 人（占全部档案 {all_total} 人的 {_pct(assessed_total, all_total)}%），"
            f"其中高风险 {high_cnt} 人、中风险 {mid_cnt} 人、低风险 {low_cnt} 人；完整危险性评估报告明细尚未接入。"
        )

        blocks: list[dict[str, Any]] = [
            {
                "type": "kpi_grid",
                "title": "风险等级已标注概况（实时主档）",
                "columns": 4,
                "items": [
                    {"label": "已标注风险人数", "value": _fmt_int(assessed_total), "unit": "人", "tone": "default"},
                    {"label": "高风险", "value": _fmt_int(high_cnt), "unit": "人", "tone": "danger" if high_cnt else "default"},
                    {"label": "中风险", "value": _fmt_int(mid_cnt), "unit": "人", "tone": "warning" if mid_cnt else "default"},
                    {"label": "低风险", "value": _fmt_int(low_cnt), "unit": "人", "tone": "default"},
                ],
            },
            {
                "type": "donut",
                "title": "已评估对象风险等级分布",
                "center_label": "已评人数",
                "center_value": _fmt_int(assessed_total),
                "items": [
                    {"name": r["risk_label"], "value": int(r["cnt"]), "percent": _pct(r["cnt"], assessed_total)}
                    for r in assessed_items
                ],
            },
            {
                "type": "table",
                "title": "人员画像风险与综合表现标签统计",
                "columns": [
                    {"key": "tag_group_name", "label": "标签组", "align": "left"},
                    {"key": "tag_name", "label": "标签名称", "align": "left"},
                    {"key": "cnt", "label": "标注人次", "align": "right"},
                ],
                "rows": r_tags.rows,
            },
            {
                "type": "accordion",
                "title": "危险性评估报告明细状态",
                "items": [
                    {
                        "header": "危险性评估报告正文与历史批次台账（待接入）",
                        "badge": "部分接入",
                        "badge_tone": "warning",
                        "fields": [
                            {"label": "已接入数据", "value": "矫正对象档案风险等级与画像标签实时数据"},
                            {"label": "待接入数据", "value": "完整评估报告编号、评估机构、评估结论与周期复评明细"},
                        ],
                    }
                ],
            },
        ]

        return ResultCardPayload(
            title=f"{scope_label}危险性评估与风险等级分布",
            scope_note="统计口径：展示矫正对象档案已标注的风险等级与画像标签实时统计；完整危险性评估报告台账待接入。",
            summary=summary,
            meta=[org or "广州市司法局", filters.time_label, "风险等级（部分实时数据）"],
            data_status="partial",
            notice="当前已接入矫正对象风险等级与画像标签实时数据，完整危险性评估报告明细台账待接入。",
            blocks=blocks,
            suggestions=["本月危险性评估指标：文化程度的数量和占比", "本月在矫概况和各区在矫排名"],
        )

    def _theme_indicator(self, filters: QueryFilters, traces: list[TraceItem]) -> ResultCardPayload:
        selected_code = filters.indicator_code or "ind_02"
        dist = self.query_indicator(
            code=selected_code,
            org_name=filters.org_name,
            start_date=filters.start_date,
            end_date=filters.end_date,
            traces=traces,
        )

        groups_payload = [
            {
                "group": g["group"],
                "items": [{"code": it["code"], "label": it["label"]} for it in g.get("items", [])],
            }
            for g in self.catalog.indicator_groups
        ]

        items_payload = [it.model_dump() for it in dist.items]
        notice = (
            "该指标当前尚未接入专题采集数据，可切换下拉框查看已实时接入的基础指标（如 1.年龄、2.文化程度、6.矫正类型、7.矫正期限、8.犯罪分布、48.综合评判）。"
            if dist.data_status == "pending_source"
            else None
        )

        return ResultCardPayload(
            title=f"危险性评估指标分布：{dist.label}",
            scope_note="收录司法部指标库 V3.0 共 7 大类 48 项三级指标；其中年龄、文化程度、矫正类型、矫正期限、犯罪分布、综合评判直连实时库，其余评估项待源表接入后自动生效。",
            summary=f"当前展示指标「{dist.label}」，{dist.sample_note}。可通过下方下拉框即时切换全部 48 项三级指标。",
            meta=[filters.org_name or "广州市司法局", filters.time_label, "危险性评估指标分布（48项）"],
            data_status=dist.data_status,
            notice=notice,
            blocks=[
                {
                    "type": "indicator_selector",
                    "title": "危险性评估三级指标分布",
                    "selected_code": dist.code,
                    "groups": groups_payload,
                    "sample_note": dist.sample_note,
                    "items": items_payload,
                }
            ],
            suggestions=["本月危险性评估次数、风险等级和评估报告", "全市在矫对象矫正类别分布"],
        )
