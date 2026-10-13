"""Agent action union. No reasoning/thought fields by design."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

ToolName = Literal[
    "validate_evm_address",
    "lookup_transaction",
    "get_native_balance",
    "estimate_native_transfer_fee",
    "create_payment_request",
]

TOOL_NAMES: tuple[str, ...] = (
    "validate_evm_address",
    "lookup_transaction",
    "get_native_balance",
    "estimate_native_transfer_fee",
    "create_payment_request",
)


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CallToolAction(_Strict):
    action: Literal["call_tool"]
    tool: ToolName
    arguments: dict[str, object]


class RespondAction(_Strict):
    action: Literal["respond"]
    message: str = Field(min_length=1, max_length=1200)


class ClarifyAction(_Strict):
    action: Literal["clarify"]
    message: str = Field(min_length=1, max_length=500)


class RefuseAction(_Strict):
    action: Literal["refuse"]
    message: str = Field(min_length=1, max_length=500)


AgentAction = Annotated[
    CallToolAction | RespondAction | ClarifyAction | RefuseAction,
    Field(discriminator="action"),
]

ParsedAction = CallToolAction | RespondAction | ClarifyAction | RefuseAction
FinalAction = RespondAction | ClarifyAction | RefuseAction
