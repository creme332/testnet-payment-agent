"""Shared provider helpers (classification, confirmations)."""

from __future__ import annotations

from payment_agent.schemas.provider import TxKind


def classify_transaction(*, to_address: str | None, input_data_present: bool) -> TxKind:
    """Classify without decoding contract input.

    No ``to`` means contract creation; non-empty input means a contract call;
    otherwise a plain native transfer.
    """
    if to_address is None:
        return "contract_creation"
    if input_data_present:
        return "contract_interaction"
    return "native_transfer"


def confirmations(latest_block: int, block_number: int) -> int:
    """``latest - block + 1``, never negative."""
    return max(0, latest_block - block_number + 1)
