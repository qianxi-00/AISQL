"""REST API routes: health, overview, indicator distribution, and session CRUD."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query, Request

from app.container import AppContainer
from app.schemas import (
    BatchDeleteRequest,
    BatchDeleteResponse,
    CreateSessionRequest,
    HealthResponse,
    IndicatorDistributionResponse,
    OverviewResponse,
    RenameSessionRequest,
    SessionDetailResponse,
    SessionListResponse,
    SessionSummary,
)

router = APIRouter()


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


@router.get("/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    c = get_container(request)
    db_ok, _ = c.db.check_connection()
    return HealthResponse(
        status="ok",
        db_connected=db_ok,
        llm_configured=c.settings.llm_configured,
        debug_trace_allowed=c.settings.debug_trace,
        datasource=c.settings.datasource_name,
        data_as_of=c.themes.get_data_as_of(),
    )


@router.get("/overview", response_model=OverviewResponse)
def overview(request: Request) -> OverviewResponse:
    c = get_container(request)
    return c.themes.get_overview()


@router.get("/themes/indicator", response_model=IndicatorDistributionResponse)
def theme_indicator(
    request: Request,
    code: str = Query(default="ind_02"),
    org_name: str | None = Query(default=None),
    start_date: str | None = Query(default=None),
    end_date: str | None = Query(default=None),
) -> IndicatorDistributionResponse:
    c = get_container(request)
    clean_org = org_name.strip() if org_name and org_name.strip() else None
    return c.themes.query_indicator(
        code=code.strip(),
        org_name=clean_org,
        start_date=start_date or None,
        end_date=end_date or None,
    )


@router.get("/sessions", response_model=SessionListResponse)
def list_sessions(
    request: Request,
    q: str = Query(default=""),
    scope: str = Query(default="all"),
) -> SessionListResponse:
    c = get_container(request)
    items = c.sessions.list_sessions(q=q, scope=scope)
    return SessionListResponse(items=[SessionSummary(**it) for it in items])


@router.post("/sessions", response_model=SessionDetailResponse)
def create_session(request: Request, body: CreateSessionRequest | None = None) -> SessionDetailResponse:
    c = get_container(request)
    title = body.title if body else "新对话"
    created = c.sessions.create_session(title=title, named=title != "新对话")
    return SessionDetailResponse(**created)


@router.get("/sessions/{session_id}", response_model=SessionDetailResponse)
def get_session(request: Request, session_id: str) -> SessionDetailResponse:
    c = get_container(request)
    detail = c.sessions.get_session(session_id, include_traces=c.settings.debug_trace)
    if detail is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return SessionDetailResponse(**detail)


@router.patch("/sessions/{session_id}", response_model=SessionDetailResponse)
def rename_session(
    request: Request,
    session_id: str,
    body: RenameSessionRequest,
) -> SessionDetailResponse:
    c = get_container(request)
    updated = c.sessions.rename_session(session_id, body.title)
    if updated is None:
        raise HTTPException(status_code=404, detail="Session not found")
    return SessionDetailResponse(**updated)


@router.delete("/sessions/{session_id}")
def delete_session(request: Request, session_id: str) -> dict[str, object]:
    c = get_container(request)
    ok = c.sessions.delete_session(session_id)
    if not ok:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"deleted": True, "id": session_id}


@router.post("/sessions/batch-delete", response_model=BatchDeleteResponse)
def batch_delete_sessions(request: Request, body: BatchDeleteRequest) -> BatchDeleteResponse:
    c = get_container(request)
    count = c.sessions.batch_delete_sessions(body.ids)
    return BatchDeleteResponse(deleted_count=count)
