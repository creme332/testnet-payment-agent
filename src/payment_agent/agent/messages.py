"""Chat-message construction and canonical action serialization.

Shared by the runtime loop and the training-data compiler so that training and
inference use one format.
"""

from __future__ import annotations

import json

from payment_agent.prompts import build_system_prompt
from payment_agent.schemas.actions import ParsedAction
from payment_agent.schemas.tools import ToolResult

Message = dict[str, str]


def serialize_action(action: ParsedAction) -> str:
    """Compact canonical JSON for an action (key order: action, tool/message, arguments)."""
    data = action.model_dump(mode="json")
    return json.dumps(data, separators=(",", ":"), ensure_ascii=False)


def build_initial_messages(user_text: str) -> list[Message]:
    return [
        {"role": "system", "content": build_system_prompt()},
        {"role": "user", "content": user_text},
    ]


def build_post_tool_messages(
    user_text: str, first_action: ParsedAction, tool_result: ToolResult
) -> list[Message]:
    return [
        *build_initial_messages(user_text),
        {"role": "assistant", "content": serialize_action(first_action)},
        {"role": "tool", "content": tool_result.to_json()},
    ]
