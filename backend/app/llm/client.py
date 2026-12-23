"""Dual-tier OpenAI-compatible LLM client: fast non-thinking JSON vs deep reasoning."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any

from openai import OpenAI

from app.config import Settings

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", flags=re.IGNORECASE | re.DOTALL)


@dataclass
class ReasoningResponse:
    content: str
    reasoning_content: str
    latency_ms: int


def extract_json_object(raw: str) -> dict[str, Any]:
    """Robustly extract a JSON object from LLM text (handles raw JSON, fenced blocks, or surrounding prose)."""
    text = (raw or "").strip()
    if not text:
        raise ValueError("Empty LLM JSON response")

    # 1. Direct parse
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Fenced ```json { ... } ```
    m_fence = _JSON_FENCE_RE.search(text)
    if m_fence:
        parsed = json.loads(m_fence.group(1))
        if isinstance(parsed, dict):
            return parsed

    # 3. Balanced brace scan from first '{'
    start = text.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(text)):
            ch = text[idx]
            if escape:
                escape = False
                continue
            if ch == "\\" and in_str:
                escape = True
                continue
            if ch == '"':
                in_str = not in_str
                continue
            if in_str:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    parsed = json.loads(text[start : idx + 1])
                    if isinstance(parsed, dict):
                        return parsed
                    break

    raise ValueError(f"Could not parse JSON object from LLM response: {text[:180]}")


def _extract_reasoning_content(message: Any) -> str:
    rc = getattr(message, "reasoning_content", None)
    if rc:
        return str(rc).strip()
    extra = getattr(message, "model_extra", None)
    if isinstance(extra, dict) and extra.get("reasoning_content"):
        return str(extra["reasoning_content"]).strip()
    return ""


class LLMRouterClient:
    """Routes fast structured tasks to non-thinking tier and SQL/Judge tasks to reasoning tier."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.total_calls: int = 0
        self._fast_client: OpenAI | None = None
        self._reasoning_client: OpenAI | None = None
        self._clients_by_timeout: dict[float, OpenAI] = {}
        if settings.llm_configured:
            self._fast_client = self._build_openai_client(settings.llm_fast_timeout_sec)
            self._reasoning_client = self._build_openai_client(settings.llm_reasoning_timeout_sec)
            self._clients_by_timeout[float(settings.llm_fast_timeout_sec)] = self._fast_client
            self._clients_by_timeout[float(settings.llm_reasoning_timeout_sec)] = self._reasoning_client

    def _build_openai_client(self, timeout: float) -> OpenAI:
        return OpenAI(
            base_url=self.settings.llm_base_url,
            api_key=self.settings.llm_api_key,
            timeout=timeout,
        )

    def _client(self, timeout: float) -> OpenAI:
        """Return a cached Keep-Alive OpenAI client for the requested timeout."""
        key = float(timeout)
        cached = self._clients_by_timeout.get(key)
        if cached is not None:
            return cached
        client = self._build_openai_client(key)
        self._clients_by_timeout[key] = client
        return client

    def call_fast_json(self, system: str, user: str, max_tokens: int = 900) -> tuple[dict[str, Any], int]:
        """Fast non-thinking JSON call with bounded max_tokens and graceful retry on unsupported params."""
        t0 = time.perf_counter()
        self.total_calls += 1
        client = self._client(self.settings.llm_fast_timeout_sec)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        model = self.settings.resolved_fast_model

        attempts: list[dict[str, Any]] = [
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "extra_body": {"thinking": {"type": "disabled"}},
                "messages": messages,
            },
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "response_format": {"type": "json_object"},
                "messages": messages,
            },
            {
                "model": model,
                "temperature": 0.0,
                "max_tokens": max_tokens,
                "messages": messages,
            },
        ]

        last_exc: Exception | None = None
        for idx, kwargs in enumerate(attempts):
            try:
                resp = client.chat.completions.create(**kwargs)
                raw = (resp.choices[0].message.content or "").strip()
                parsed = extract_json_object(raw)
                return parsed, int((time.perf_counter() - t0) * 1000)
            except Exception as exc:
                last_exc = exc
                # Retry only on parameter rejection (400 / invalid_request / unsupported)
                err_str = str(exc).lower()
                is_param_err = any(
                    tok in err_str for tok in ("400", "invalid", "unsupported", "extra_body", "thinking", "response_format")
                )
                if idx < len(attempts) - 1 and is_param_err:
                    continue
                raise

        raise RuntimeError(f"Fast JSON LLM call failed: {last_exc}")

    def call_reasoning(self, system: str, user: str, max_tokens: int = 4096) -> ReasoningResponse:
        """Deep reasoning call with thinking enabled, bounded max_tokens, and NO temperature parameter."""
        t0 = time.perf_counter()
        self.total_calls += 1
        client = self._client(self.settings.llm_reasoning_timeout_sec)
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        model = self.settings.resolved_reasoning_model
        effort = self.settings.llm_reasoning_effort

        attempts: list[dict[str, Any]] = [
            {
                "model": model,
                "reasoning_effort": effort,
                "max_tokens": max_tokens,
                "extra_body": {"thinking": {"type": "enabled"}},
                "messages": messages,
            },
            {
                "model": model,
                "max_tokens": max_tokens,
                "extra_body": {"thinking": {"type": "enabled"}},
                "messages": messages,
            },
            {
                "model": model,
                "max_tokens": max_tokens,
                "messages": messages,
            },
        ]

        last_exc: Exception | None = None
        for idx, kwargs in enumerate(attempts):
            try:
                resp = client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                content = (msg.content or "").strip()
                reasoning = _extract_reasoning_content(msg)
                return ReasoningResponse(
                    content=content,
                    reasoning_content=reasoning,
                    latency_ms=int((time.perf_counter() - t0) * 1000),
                )
            except Exception as exc:
                last_exc = exc
                err_str = str(exc).lower()
                is_param_err = any(
                    tok in err_str for tok in ("400", "invalid", "unsupported", "reasoning_effort", "extra_body", "thinking")
                )
                if idx < len(attempts) - 1 and is_param_err:
                    continue
                raise

        raise RuntimeError(f"Reasoning LLM call failed: {last_exc}")
