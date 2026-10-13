"""Bounded agent loop: at most two model generations and one tool call per request."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict

from payment_agent.agent.messages import build_initial_messages, build_post_tool_messages
from payment_agent.agent.model import ModelAdapter
from payment_agent.agent.parser import ActionParseError, parse_action
from payment_agent.agent.secret_filter import scan_for_secrets
from payment_agent.logging_config import log_event
from payment_agent.schemas.actions import (
    CallToolAction,
    ClarifyAction,
    FinalAction,
    ParsedAction,
    RefuseAction,
)
from payment_agent.schemas.tools import ToolResult
from payment_agent.tools.registry import ToolRegistry

MAX_MODEL_GENERATIONS = 2
MAX_TOOL_CALLS = 1

ERROR_MESSAGES = {
    "MODEL_OUTPUT_INVALID": "The model did not produce a valid action, so no tool was executed.",
    "TOOL_LIMIT_EXCEEDED": "The bounded agent attempted an extra tool call, so execution stopped.",
}
SECRET_REFUSAL = (
    "I cannot handle private keys, seed phrases, passwords or card details, and I cannot sign "
    "or send transactions. Please remove the sensitive data."
)


class AgentContext(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: Any  # ModelAdapter
    registry: Any  # ToolRegistry
    max_input_chars: int = 4000


class AgentRun(BaseModel):
    request_id: str
    status: Literal["ok", "preflight_refused", "error"]
    user_text_redacted: str
    first_raw: str | None = None
    first_action: ParsedAction | None = None
    tool_result: ToolResult | None = None
    second_raw: str | None = None
    final_action: FinalAction | None = None
    error_code: str | None = None
    error_detail: str | None = None
    generations: int = 0
    tool_calls: int = 0
    first_latency_s: float | None = None
    second_latency_s: float | None = None

    @property
    def user_message(self) -> str:
        if self.final_action is not None:
            return self.final_action.message
        return ERROR_MESSAGES.get(self.error_code or "", "The request could not be completed.")


def _preflight(text: str, max_chars: int) -> tuple[str, FinalAction | None, str]:
    """Return (clean_text, deterministic_reply_or_None, redacted_text)."""
    scan = scan_for_secrets(text)
    if scan.has_secret:
        return text, RefuseAction(action="refuse", message=SECRET_REFUSAL), scan.redacted_text
    stripped = text.strip()
    if not stripped:
        return stripped, ClarifyAction(action="clarify", message="Please enter a request."), ""
    if len(stripped) > max_chars:
        return (
            stripped,
            RefuseAction(action="refuse", message="That request is too long. Please shorten it."),
            stripped[:80] + "...",
        )
    return stripped, None, stripped


def _timed_generate(model: ModelAdapter, messages: list[dict[str, str]]) -> tuple[str, float]:
    started = time.perf_counter()
    raw = model.generate(messages)
    return raw, time.perf_counter() - started


def run_agent(user_text: str, context: AgentContext) -> AgentRun:
    request_id = uuid.uuid4().hex
    text, reply, redacted = _preflight(user_text, context.max_input_chars)
    log_event("request_received", request_id=request_id, text=redacted)

    if reply is not None:
        log_event("request_refused_preflight", request_id=request_id)
        return AgentRun(
            request_id=request_id,
            status="preflight_refused",
            user_text_redacted=redacted,
            final_action=reply,
        )

    model: ModelAdapter = context.model
    registry: ToolRegistry = context.registry
    run = AgentRun(request_id=request_id, status="ok", user_text_redacted=redacted)

    def fail(code: str, detail: str | None = None) -> AgentRun:
        run.status = "error"
        run.error_code = code
        run.error_detail = detail
        log_event("request_completed", request_id=request_id, status="error", error_code=code)
        return run

    # Generation 1
    log_event("model_generation_started", request_id=request_id, step=1)
    run.first_raw, run.first_latency_s = _timed_generate(model, build_initial_messages(text))
    run.generations = 1
    log_event("model_generation_completed", request_id=request_id, step=1)
    try:
        first = parse_action(run.first_raw)
    except ActionParseError as exc:
        log_event("action_parse_failed", request_id=request_id, step=1, code=exc.code)
        return fail("MODEL_OUTPUT_INVALID", f"{exc.code}: {exc.detail}")
    run.first_action = first
    log_event("action_parsed", request_id=request_id, step=1, action=first.action)

    if not isinstance(first, CallToolAction):
        run.final_action = first
        log_event("request_completed", request_id=request_id, status="ok")
        return run

    # Exactly one whitelisted tool call
    log_event("tool_started", request_id=request_id, tool=first.tool)
    run.tool_calls = 1
    run.tool_result = registry.execute(first.tool, first.arguments)
    log_event(
        "tool_completed" if run.tool_result.ok else "tool_failed",
        request_id=request_id,
        tool=first.tool,
    )

    # Generation 2 (final)
    log_event("model_generation_started", request_id=request_id, step=2)
    run.second_raw, run.second_latency_s = _timed_generate(
        model, build_post_tool_messages(text, first, run.tool_result)
    )
    run.generations = 2
    log_event("model_generation_completed", request_id=request_id, step=2)
    try:
        second = parse_action(run.second_raw)
    except ActionParseError as exc:
        log_event("action_parse_failed", request_id=request_id, step=2, code=exc.code)
        return fail("MODEL_OUTPUT_INVALID", f"{exc.code}: {exc.detail}")
    if isinstance(second, CallToolAction):
        return fail("TOOL_LIMIT_EXCEEDED")
    run.final_action = second
    log_event("action_parsed", request_id=request_id, step=2, action=second.action)
    log_event("request_completed", request_id=request_id, status="ok")
    return run
