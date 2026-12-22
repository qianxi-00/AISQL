"""Transparent SSE streaming chat endpoint (POST /api/v1/chat/stream)."""

from __future__ import annotations

import asyncio
import json
import uuid
from typing import Any, AsyncGenerator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.api.routes import get_container
from app.schemas import ChatStreamRequest, ResultCardPayload, TraceItem

router = APIRouter()


def _sse_frame(payload: dict[str, Any]) -> str:
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@router.post("/chat/stream")
async def chat_stream(request: Request, body: ChatStreamRequest) -> StreamingResponse:
    c = get_container(request)

    # Effective debug trace gate: MUST be enabled on server AND requested by client
    effective_debug_trace = bool(c.settings.debug_trace and body.debug_trace)

    # Resolve or create session
    session = c.sessions.get_session(body.session_id, include_traces=False) if body.session_id else None
    if session is None:
        session = c.sessions.create_session(title="新对话", named=False)

    session_id = session["id"]
    session_title = session["title"]
    if session_title == "新对话" and not session.get("messages"):
        session_title = body.question.strip()[:60] or "新对话"

    message_id = f"m_{uuid.uuid4().hex[:12]}"
    session_context = session.get("context") or {}
    recent_turns = c.sessions.get_recent_turns(session_id, limit=3)

    async def event_generator() -> AsyncGenerator[str, None]:
        # 1. Initial meta frame
        yield _sse_frame(
            {
                "type": "meta",
                "session_id": session_id,
                "session_title": session_title,
                "message_id": message_id,
                "debug_trace": effective_debug_trace,
            }
        )

        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

        def on_stage(stage: str, label: str) -> None:
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {"type": "stage", "stage": stage, "label": label},
            )

        def on_trace(item: TraceItem) -> None:
            if not effective_debug_trace:
                return
            loop.call_soon_threadsafe(
                queue.put_nowait,
                {
                    "type": "trace",
                    "step": item.step,
                    "title": item.title,
                    "status": item.status,
                    "duration_ms": item.duration_ms,
                    "detail": item.detail,
                },
            )

        result_holder: dict[str, Any] = {}
        error_holder: list[Exception] = []

        def worker() -> None:
            try:
                res = c.agent.run(
                    question=body.question,
                    session_context=session_context,
                    recent_turns=recent_turns,
                    org_context=body.org_context,
                    on_stage=on_stage,
                    on_trace=on_trace,
                )
                result_holder["state"] = res
            except Exception as exc:
                error_holder.append(exc)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, None)

        task = loop.run_in_executor(None, worker)

        # Drain stage & trace events in real time while LangGraph executes
        while True:
            event = await queue.get()
            if event is None:
                break
            yield _sse_frame(event)

        await task

        if error_holder:
            yield _sse_frame(
                {
                    "type": "error",
                    "code": "QUERY_EXECUTION_ERROR",
                    "message": str(error_holder[0]),
                }
            )
            return

        state = result_holder.get("state") or {}
        card: ResultCardPayload | None = state.get("card")
        summary: str = state.get("summary") or (card.summary if card else "")
        traces: list[TraceItem] = state.get("traces") or []
        updated_context: dict[str, Any] = state.get("updated_context") or {}

        # 2. Stream delta summary chunks
        chunk_size = 24
        for idx in range(0, len(summary), chunk_size):
            yield _sse_frame({"type": "delta", "text": summary[idx : idx + chunk_size]})

        # 3. Structured ResultCardPayload
        card_dict = card.model_dump() if card else None
        if card_dict is not None:
            yield _sse_frame({"type": "card", "card": card_dict})

        # 4. Persist conversation turn to SQLite (only keep traces when effective_debug_trace is True)
        stored_traces = [t.model_dump() for t in traces] if effective_debug_trace else None
        c.sessions.append_turn(
            session_id=session_id,
            user_question=body.question,
            assistant_text=summary,
            card=card_dict,
            traces=stored_traces,
            context=updated_context,
            assistant_message_id=message_id,
        )

        # 5. Final done frame
        yield _sse_frame(
            {
                "type": "done",
                "message_id": message_id,
                "context": {
                    "org_name": updated_context.get("org_name"),
                    "time_range": updated_context.get("time_range"),
                    "person_name": updated_context.get("person_name"),
                },
            }
        )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
