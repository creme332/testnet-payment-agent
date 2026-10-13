"""Fake models for evaluation tests."""

from __future__ import annotations

import json

from payment_agent.agent.messages import serialize_action
from payment_agent.agent.parser import parse_action
from payment_agent.schemas.evaluation import Scenario


class OracleModel:
    """Returns the expected action for every scenario (a perfect model)."""

    def __init__(self, scenarios: list[Scenario]) -> None:
        self._by_message: dict[str, list[Scenario]] = {}
        for s in scenarios:
            self._by_message.setdefault(s.user_message, []).append(s)
        self.calls = 0

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls += 1
        candidates = self._by_message[messages[1]["content"]]
        scn = candidates[0]
        if messages[-1]["role"] == "tool":
            # Several scenarios share one user message but differ in mock state / tool result.
            tool_json = json.loads(messages[-1]["content"])
            scn = next(c for c in candidates if c.tool_result == tool_json)
            assert scn.expected_final_action is not None
            return serialize_action(parse_action(json.dumps(scn.expected_final_action)))
        return serialize_action(parse_action(json.dumps(scn.expected_first_action)))


class ConstantModel:
    def __init__(self, text: str) -> None:
        self.text = text

    def generate(self, messages: list[dict[str, str]]) -> str:
        return self.text
