"""Strict action parsing. No eval, no JSON5, no regex extraction, no repair."""

from __future__ import annotations

import json
from typing import Any

from pydantic import TypeAdapter, ValidationError

from payment_agent.schemas.actions import AgentAction, CallToolAction, ParsedAction
from payment_agent.tools.registry import ToolRegistry

_ADAPTER: TypeAdapter[AgentAction] = TypeAdapter(AgentAction)
MAX_RAW_CHARS = 8000


class ActionParseError(Exception):
    """Model output was not exactly one valid action. Carries a short, non-sensitive reason."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail


def _no_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"duplicate key {key!r}")
        out[key] = value
    return out


def _reject_constant(name: str) -> Any:
    raise ValueError(f"invalid constant {name}")


def parse_action(raw: str) -> ParsedAction:
    """Parse the entire output as one JSON object and validate it.

    For ``call_tool`` the arguments are additionally validated against that tool's
    own argument model.
    """
    text = raw.strip()
    if not text:
        raise ActionParseError("EMPTY_OUTPUT", "Output is empty.")
    if len(text) > MAX_RAW_CHARS:
        raise ActionParseError("OUTPUT_TOO_LONG", "Output is too long.")
    if "```" in text:
        raise ActionParseError("CODE_FENCE", "Code fences are not allowed.")
    try:
        obj = json.loads(
            text, object_pairs_hook=_no_duplicate_keys, parse_constant=_reject_constant
        )
    except (ValueError, RecursionError) as exc:
        raise ActionParseError("INVALID_JSON", f"Not a single valid JSON object: {exc}") from exc
    if not isinstance(obj, dict):
        raise ActionParseError("NOT_AN_OBJECT", "Top-level JSON value must be an object.")
    try:
        action = _ADAPTER.validate_python(obj)
    except ValidationError as exc:
        first = exc.errors()[0]
        loc = ".".join(str(p) for p in first["loc"])
        raise ActionParseError("SCHEMA_VIOLATION", f"{loc}: {first['type']}") from exc
    if isinstance(action, CallToolAction):
        try:
            ToolRegistry.validate_arguments(action.tool, action.arguments)
        except ValidationError as exc:
            first = exc.errors()[0]
            loc = ".".join(str(p) for p in first["loc"])
            raise ActionParseError(
                "INVALID_ARGUMENTS", f"{action.tool}.{loc}: {first['type']}"
            ) from exc
    return action
