"""Pydantic schemas adhering strictly to docs/api_contract.md."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

DataStatus = Literal["live", "partial", "pending_source"]


class HealthResponse(BaseModel):
    status: str = "ok"
    db_connected: bool
    llm_configured: bool
    debug_trace_allowed: bool
    datasource: str
    data_as_of: str


class KpiItem(BaseModel):
    id: str | None = None
    label: str
    value: str
    unit: str = ""
    prompt: str | None = None
    tone: str = "default"
    data_status: DataStatus | None = None


class ThemeMeta(BaseModel):
    id: str
    label: str
    prompt: str
    data_status: DataStatus


class IndicatorItem(BaseModel):
    code: str
    label: str


class IndicatorGroup(BaseModel):
    group: str
    items: list[IndicatorItem]


class OverviewResponse(BaseModel):
    title: str
    greeting: str
    description: str
    subtitle: str
    data_as_of: str
    kpis: list[KpiItem]
    themes: list[ThemeMeta]
    indicator_groups: list[IndicatorGroup]


class DistributionItem(BaseModel):
    name: str
    value: int | float
    percent: float


class IndicatorDistributionResponse(BaseModel):
    code: str
    label: str
    data_status: DataStatus
    sample_note: str
    items: list[DistributionItem]


class OrgContext(BaseModel):
    org_level: str = "city"
    org_code: str | None = None
    org_name: str | None = None


class ChatStreamRequest(BaseModel):
    session_id: str | None = None
    question: str = Field(..., min_length=1, max_length=2000)
    debug_trace: bool = True
    org_context: OrgContext | None = None


class DisambiguationOption(BaseModel):
    label: str
    prompt: str


class ResultCardPayload(BaseModel):
    title: str
    scope_note: str
    summary: str
    meta: list[str] = Field(default_factory=list)
    data_status: DataStatus = "live"
    notice: str | None = None
    disambiguation_options: list[DisambiguationOption] = Field(default_factory=list)
    blocks: list[dict[str, Any]] = Field(default_factory=list)
    suggestions: list[str] = Field(default_factory=list)


class TraceItem(BaseModel):
    step: str
    title: str
    status: Literal["running", "done", "repaired", "skipped", "error"] = "done"
    duration_ms: int = 0
    detail: dict[str, Any] = Field(default_factory=dict)


class SessionSummary(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    message_count: int
    preview: str = ""


class SessionListResponse(BaseModel):
    items: list[SessionSummary]


class CreateSessionRequest(BaseModel):
    title: str = Field(default="新对话", max_length=60)


class RenameSessionRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=60)


class BatchDeleteRequest(BaseModel):
    ids: list[str] = Field(..., min_length=1)


class BatchDeleteResponse(BaseModel):
    deleted_count: int


class MessageRecord(BaseModel):
    id: str
    role: Literal["user", "assistant"]
    content: str
    card: dict[str, Any] | None = None
    traces: list[dict[str, Any]] | None = None
    created_at: str


class SessionDetailResponse(BaseModel):
    id: str
    title: str
    created_at: str
    updated_at: str
    context: dict[str, Any] = Field(default_factory=dict)
    messages: list[MessageRecord] = Field(default_factory=list)
