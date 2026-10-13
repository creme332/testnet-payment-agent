"""Model adapter protocol plus a scripted fake for tests.

The Qwen/PEFT loader lives here in Milestone 4; Milestones 1-3 only need the protocol.
"""

from __future__ import annotations

from typing import Protocol


class ModelAdapter(Protocol):
    def generate(self, messages: list[dict[str, str]]) -> str:
        """Return the raw assistant text for the given chat messages."""
        ...


class ScriptedModel:
    """Returns canned outputs in order; records the messages it was given."""

    def __init__(self, outputs: list[str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[list[dict[str, str]]] = []

    def generate(self, messages: list[dict[str, str]]) -> str:
        self.calls.append(messages)
        if not self._outputs:
            raise AssertionError(
                "ScriptedModel exhausted: the loop made an unexpected extra generation"
            )
        return self._outputs.pop(0)
