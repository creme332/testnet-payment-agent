"""Deterministic offline provider driven by a JSON fixture. No randomness, no network."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from payment_agent.providers.base import classify_transaction
from payment_agent.schemas.provider import (
    BalanceResult,
    GasPriceResult,
    Network,
    NormalizedTransaction,
    ProviderError,
)
from payment_agent.settings import SEPOLIA_CHAIN_ID


class MockChainProvider:
    """Simulates Sepolia (chain id 11155111) from fixture data."""

    network: Network = "mock"
    chain_id: int = SEPOLIA_CHAIN_ID

    def __init__(self, state: dict[str, Any]) -> None:
        self._latest_block = int(state["latest_block"])
        self._gas_price_wei = int(state["gas_price_wei"])
        self._transactions = {k.lower(): v for k, v in state.get("transactions", {}).items()}
        self._balances = {k.lower(): int(v) for k, v in state.get("balances", {}).items()}

    @classmethod
    def from_file(cls, path: Path) -> MockChainProvider:
        return cls(json.loads(path.read_text()))

    def get_latest_block_number(self) -> int:
        return self._latest_block

    def get_gas_price(self) -> GasPriceResult:
        return GasPriceResult(gas_price_wei=self._gas_price_wei, block_number=self._latest_block)

    def get_balance(self, address: str) -> BalanceResult:
        return BalanceResult(
            address=address,
            balance_wei=self._balances.get(address.lower(), 0),
            block_number=self._latest_block,
        )

    def get_transaction(self, tx_hash: str) -> NormalizedTransaction:
        raw = self._transactions.get(tx_hash.lower())
        if raw is None:
            return NormalizedTransaction(found=False, status="not_found", tx_hash=tx_hash)
        to_address = raw.get("to")
        input_present = bool(raw.get("input_data_present", False))
        price = raw.get("effective_gas_price_wei")
        gas_used = raw.get("gas_used")
        block = raw.get("block_number")
        return NormalizedTransaction(
            found=True,
            status=raw["status"],
            tx_hash=tx_hash,
            from_address=raw["from"],
            to_address=to_address,
            value_wei=int(raw["value_wei"]),
            block_number=None if block is None else int(block),
            gas_used=None if gas_used is None else int(gas_used),
            effective_gas_price_wei=None if price is None else int(price),
            input_data_present=input_present,
            transaction_kind=classify_transaction(
                to_address=to_address, input_data_present=input_present
            ),
            assumptions=list(raw.get("assumptions", [])),
        )


def unavailable(message: str = "Provider unavailable.") -> ProviderError:
    return ProviderError("RPC_UNAVAILABLE", message, retryable=True)
