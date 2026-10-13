"""Provider-level data shapes and the read-only provider protocol."""

from __future__ import annotations

from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict

Network = Literal["sepolia", "mock"]
TxStatus = Literal["pending", "success", "reverted", "not_found"]
TxKind = Literal["native_transfer", "contract_interaction", "contract_creation", "unknown"]


class ProviderError(Exception):
    """Stable, concise provider failure. Never carries raw stack traces."""

    def __init__(self, code: str, message: str, retryable: bool = False) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retryable = retryable


class NormalizedTransaction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    found: bool
    status: TxStatus
    tx_hash: str
    from_address: str | None = None
    to_address: str | None = None
    value_wei: int | None = None
    block_number: int | None = None
    gas_used: int | None = None
    effective_gas_price_wei: int | None = None
    input_data_present: bool | None = None
    transaction_kind: TxKind = "unknown"
    assumptions: list[str] = []


class BalanceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    address: str
    balance_wei: int
    block_number: int


class GasPriceResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gas_price_wei: int
    block_number: int


class ChainProvider(Protocol):
    """Read-only chain access. No signing or broadcast methods may ever be added."""

    network: Network
    chain_id: int

    def get_transaction(self, tx_hash: str) -> NormalizedTransaction: ...

    def get_balance(self, address: str) -> BalanceResult: ...

    def get_gas_price(self) -> GasPriceResult: ...

    def get_latest_block_number(self) -> int: ...
