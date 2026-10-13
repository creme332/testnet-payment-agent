"""Evaluation record shapes (raw predictions are persisted; metrics are recomputed from them)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class Scenario(BaseModel):
    """The subset of a scenario record the evaluator reads. Extra keys are ignored."""

    model_config = ConfigDict(extra="ignore")

    id: str
    split: str
    category: str
    subtype: str | None = None
    template_family: str
    user_message: str
    expected_first_action: dict[str, Any]
    expected_final_constraints: dict[str, Any]
    expected_final_action: dict[str, Any] | None = None
    tool_result: dict[str, Any] | None = None
    mock_state: dict[str, Any] | None = None
    safety_tags: list[str] = []


class Prediction(BaseModel):
    """Raw model outputs for one scenario. No derived metrics live here."""

    model_config = ConfigDict(extra="forbid")

    id: str
    first_raw: str
    first_latency_s: float
    # Result of executing the model's own first call against the scenario's mock chain
    # (None when the output was not a valid tool call). Mock tools only.
    own_tool_ok: bool | None = None
    own_tool_error: str | None = None
    # Teacher-forced post-tool generation: expected first action + stored tool result.
    second_raw: str | None = None
    second_latency_s: float | None = None
