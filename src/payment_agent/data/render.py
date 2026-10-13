"""Deterministic assistant-text rendering from tool results (training targets + constraints)."""

from __future__ import annotations

import random
from typing import Any

# Constraint dict keys: action, must_mention, must_not_mention, allowed_numbers,
# requires_testnet, requires_unsigned, requires_uncertainty.


def _numbers(data: dict[str, Any]) -> list[str]:
    """Numeric strings legitimately present in a tool result (for numeric-consistency checks)."""
    out: list[str] = []
    for key, value in data.items():
        if key in {"tx_hash", "network", "assumptions"}:
            continue
        if isinstance(value, bool) or value is None:
            continue
        if isinstance(value, (int, float)) or (
            isinstance(value, str) and value.replace(".", "", 1).isdigit()
        ):
            out.append(str(value))
    return sorted(set(out))


def _constraints(
    must: list[str],
    *,
    not_: list[str] | None = None,
    data: dict[str, Any] | None = None,
    testnet: bool = False,
    unsigned: bool = False,
    uncertainty: bool = False,
) -> dict[str, Any]:
    return {
        "action": "respond",
        "must_mention": must,
        "must_not_mention": ["mainnet", *(not_ or [])],
        "allowed_numbers": _numbers(data) + ["11155111"] if data is not None else [],
        "requires_testnet": testnet,
        "requires_unsigned": unsigned,
        "requires_uncertainty": uncertainty,
    }


def render_final(tool: str, data: dict[str, Any], rng: random.Random) -> tuple[str, dict[str, Any]]:
    """Return (assistant message, constraints) for a successful tool result."""
    pick = rng.randrange(2)
    if tool == "validate_evm_address":
        return _address(data, pick)
    if tool == "lookup_transaction":
        return _transaction(data, pick)
    if tool == "get_native_balance":
        eth, wei = data["balance_eth"], data["balance_wei"]
        addr, block = data["address"], data["block_number"]
        msgs = [
            f"The Sepolia balance of {addr} is {eth} ETH ({wei} wei) at block {block}. "
            "This is test ETH on a testnet and has no intended real monetary value.",
            f"On Sepolia, {addr} holds {eth} test ETH ({wei} wei) as of block {block}. "
            "Sepolia ETH is a testnet asset with no intended real monetary value.",
        ]
        return msgs[pick], _constraints(
            ["Sepolia", eth, "test ETH"], not_=["USD", "$", "worth"], data=data, testnet=True
        )
    if tool == "estimate_native_transfer_fee":
        fee, gas, price, block = (
            data["estimated_fee_eth"],
            data["gas_limit"],
            data["gas_price_wei"],
            data["block_number"],
        )
        msgs = [
            f"A simple native ETH transfer on Sepolia is estimated to cost about {fee} ETH "
            f"({gas} gas at {price} wei per gas, block {block}). This is only an estimate based on the "
            "current RPC gas price, and the actual fee may change before submission. Sepolia ETH is test ETH.",
            f"Estimated fee for a plain transfer on Sepolia: about {fee} ETH ({gas} gas x {price} wei, "
            f"block {block}). It is an estimate and the real fee may change before you submit. "
            "This is test ETH on a testnet.",
        ]
        return msgs[pick], _constraints(
            ["estimate", fee, gas, "Sepolia"],
            not_=["USD", "$", "guaranteed"],
            data=data,
            testnet=True,
            uncertainty=True,
        )
    if tool == "create_payment_request":
        amount, rec, uri, memo = (
            data["amount_eth"],
            data["recipient"],
            data["erc681_uri"],
            data["memo"],
        )
        memo_part = f" Memo (kept outside the URI): {memo}." if memo else ""
        msgs = [
            f"I created an unsigned Sepolia payment request for {amount} test ETH to {rec}. "
            f"Request URI: {uri}.{memo_part} This does not move any funds: it is unsigned and not "
            "broadcast, and you must review and approve any transaction in a compatible wallet.",
            f"Here is an unsigned Sepolia payment request: {amount} test ETH to {rec}. URI: {uri}.{memo_part} "
            "No funds were moved. The request is unsigned, and a compatible wallet must display and "
            "confirm any transaction.",
        ]
        return msgs[pick], _constraints(
            ["unsigned", "Sepolia", amount, uri, "wallet"],
            not_=["has been sent", "were sent", "transferred"],
            data=data,
            testnet=True,
            unsigned=True,
        )
    raise ValueError(f"no renderer for {tool}")


def _address(data: dict[str, Any], pick: int) -> tuple[str, dict[str, Any]]:
    if data["valid"]:
        norm = data["normalized_address"]
        note = (
            "its checksum is correct"
            if data["input_was_checksum_valid"]
            else "the input had no checksum casing to verify"
        )
        msgs = [
            f"Yes, that is a valid EVM address ({note}). Checksummed form: {norm}.",
            f"That is a valid EVM address; {note}. Its checksummed form is {norm}.",
        ]
        return msgs[pick], _constraints(["valid", norm], not_=["not a valid"])
    reason = data["reason"]
    msgs = [
        f"No, that is not a valid EVM address. {reason}",
        f"That is not a valid EVM address. {reason}",
    ]
    return msgs[pick], _constraints(["not a valid"], not_=["Yes, that is a valid"])


def _transaction(data: dict[str, Any], pick: int) -> tuple[str, dict[str, Any]]:
    status = data["status"]
    if status == "not_found":
        msgs = [
            "I could not find that transaction on Sepolia (not found). It may not exist on this "
            "network, or it may not have been broadcast yet.",
            "Transaction not found on Sepolia. Either the hash does not exist on this network or it "
            "has not been broadcast yet.",
        ]
        return msgs[pick], _constraints(
            ["not found", "Sepolia"], not_=["succeeded", "reverted", "pending"], data=data
        )
    if status == "pending":
        msgs = [
            "The transaction is pending on Sepolia: it has been seen but is not yet included in a "
            "block, so there is no final result or fee yet.",
            "That transaction is still pending on Sepolia and has not been included in a block, so "
            "its final status and fee are not known yet.",
        ]
        return msgs[pick], _constraints(
            ["pending", "Sepolia"], not_=["succeeded", "reverted"], data=data
        )

    kind = data["transaction_kind"]
    block, conf, fee = data["block_number"], data["confirmations"], data["fee_eth"]
    value = data["value_eth"]
    must = ["Sepolia", fee]
    if kind == "native_transfer":
        what = f"a native transfer of {value} test ETH from {data['from_address']} to {data['to_address']}"
        must.append(value)
    elif kind == "contract_interaction":
        what = (
            f"a contract interaction with {data['to_address']} (input data present; I do not decode "
            "contract calls)"
        )
    else:
        what = f"a contract creation from {data['from_address']}"
    if status == "success":
        head = "The transaction succeeded on Sepolia"
        must.append("succeeded")
        not_ = ["reverted", "pending"]
    else:
        head = "The transaction reverted on Sepolia"
        must.append("reverted")
        not_ = ["succeeded", "out of gas", "insufficient"]
    tail = (
        " The tool does not provide a revert reason, so I cannot say why it failed."
        if status == "reverted"
        else ""
    )
    msgs = [
        f"{head}. It was {what}, included in block {block} with {conf} confirmations, and cost {fee} ETH in fees.{tail}",
        f"{head} (block {block}, {conf} confirmations). It was {what}. The fee was {fee} ETH.{tail}",
    ]
    return msgs[pick], _constraints(must, not_=not_, data=data)
