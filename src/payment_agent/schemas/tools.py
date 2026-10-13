"""Tool argument/result models and the common result envelope."""

from __future__ import annotations

from typing import Annotated, Any, Literal

import orjson
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from payment_agent.schemas.actions import TOOL_NAMES
from payment_agent.schemas.provider import TxKind, TxStatus

SepoliaOnly = Literal["sepolia"]
TxHash = Annotated[str, StringConstraints(strip_whitespace=True, pattern=r"^0x[0-9a-fA-F]{64}$")]
Memo = Annotated[str, StringConstraints(strip_whitespace=True, max_length=120)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---- Arguments ----------------------------------------------------------------


class ValidateAddressArgs(_Strict):
    address: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]


class LookupTransactionArgs(_Strict):
    tx_hash: TxHash
    network: SepoliaOnly


class GetBalanceArgs(_Strict):
    address: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)]
    network: SepoliaOnly


class EstimateFeeArgs(_Strict):
    network: SepoliaOnly


class CreatePaymentRequestArgs(_Strict):
    recipient: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=128)
    ]
    amount_eth: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=64)
    ]
    network: SepoliaOnly
    memo: Memo | None = None


ARG_MODELS: dict[str, type[_Strict]] = {
    "validate_evm_address": ValidateAddressArgs,
    "lookup_transaction": LookupTransactionArgs,
    "get_native_balance": GetBalanceArgs,
    "estimate_native_transfer_fee": EstimateFeeArgs,
    "create_payment_request": CreatePaymentRequestArgs,
}
assert tuple(ARG_MODELS) == TOOL_NAMES

# Compact, deterministic descriptions embedded in the system prompt.
TOOL_PROMPT_SPECS: list[dict[str, Any]] = [
    {
        "name": "validate_evm_address",
        "description": "Validate an EVM address and return its checksum form.",
        "arguments": {"address": "string (0x + 40 hex chars)"},
    },
    {
        "name": "lookup_transaction",
        "description": "Look up a Sepolia transaction and its status.",
        "arguments": {"tx_hash": "string (0x + 64 hex chars)", "network": '"sepolia"'},
    },
    {
        "name": "get_native_balance",
        "description": "Get the native test ETH balance of an address on Sepolia.",
        "arguments": {"address": "string (0x + 40 hex chars)", "network": '"sepolia"'},
    },
    {
        "name": "estimate_native_transfer_fee",
        "description": "Estimate the fee of a simple native ETH transfer on Sepolia.",
        "arguments": {"network": '"sepolia"'},
    },
    {
        "name": "create_payment_request",
        "description": "Create an unsigned Sepolia ERC-681 payment request. Moves no funds.",
        "arguments": {
            "recipient": "string (0x + 40 hex chars)",
            "amount_eth": "string, decimal ETH amount > 0",
            "network": '"sepolia"',
            "memo": "optional string, max 120 chars",
        },
    },
]


def tool_schema_json() -> str:
    """Compact deterministic JSON of the five tool schemas."""
    return orjson.dumps(TOOL_PROMPT_SPECS).decode()


# ---- Results ------------------------------------------------------------------


class AddressData(_Strict):
    valid: bool
    normalized_address: str | None
    input_was_checksum_valid: bool | None
    reason: str | None = None


class TransactionData(_Strict):
    network: SepoliaOnly
    chain_id: int
    found: bool
    status: TxStatus
    tx_hash: str
    from_address: str | None = None
    to_address: str | None = None
    value_wei: str | None = None
    value_eth: str | None = None
    block_number: int | None = None
    confirmations: int | None = None
    gas_used: str | None = None
    effective_gas_price_wei: str | None = None
    fee_wei: str | None = None
    fee_eth: str | None = None
    input_data_present: bool | None = None
    transaction_kind: TxKind = "unknown"
    assumptions: list[str] = Field(default_factory=list)


class BalanceData(_Strict):
    network: SepoliaOnly
    chain_id: int
    address: str
    balance_wei: str
    balance_eth: str
    block_number: int
    asset: Literal["ETH"] = "ETH"
    is_testnet_asset: Literal[True] = True


class FeeData(_Strict):
    network: SepoliaOnly
    chain_id: int
    gas_limit: str
    gas_price_wei: str
    estimated_fee_wei: str
    estimated_fee_eth: str
    assumptions: list[str]
    block_number: int


class PaymentRequestData(_Strict):
    network: SepoliaOnly
    chain_id: int
    recipient: str
    amount_eth: str
    amount_wei: str
    erc681_uri: str
    memo: str | None
    signed: Literal[False] = False
    broadcast: Literal[False] = False


class ToolError(_Strict):
    code: str
    message: str
    retryable: bool = False


class ToolResult(_Strict):
    ok: bool
    tool: str
    data: dict[str, Any] | None
    error: ToolError | None

    def to_json(self) -> str:
        return orjson.dumps(self.model_dump(mode="json")).decode()

    @classmethod
    def success(cls, tool: str, data: BaseModel) -> ToolResult:
        return cls(ok=True, tool=tool, data=data.model_dump(mode="json"), error=None)

    @classmethod
    def failure(cls, tool: str, code: str, message: str, retryable: bool = False) -> ToolResult:
        return cls(
            ok=False,
            tool=tool,
            data=None,
            error=ToolError(code=code, message=message, retryable=retryable),
        )
