"""create_payment_request: pure, no RPC, never signs or sends."""

from __future__ import annotations

from decimal import Decimal

from payment_agent.schemas.tools import CreatePaymentRequestArgs, PaymentRequestData, ToolResult
from payment_agent.settings import SEPOLIA_CHAIN_ID
from payment_agent.tools.address import check_address
from payment_agent.units import AmountError, eth_to_wei, format_decimal, parse_eth_amount

_TOOL = "create_payment_request"


def build_erc681_uri(recipient: str, chain_id: int, amount_wei: int) -> str:
    return f"ethereum:{recipient}@{chain_id}?value={amount_wei}"


def create_payment_request(args: CreatePaymentRequestArgs, max_payment_eth: Decimal) -> ToolResult:
    checked = check_address(args.recipient)
    if not checked.valid or checked.normalized_address is None:
        return ToolResult.failure(
            _TOOL, "INVALID_INPUT", "The recipient is not a valid EVM address."
        )
    try:
        amount = parse_eth_amount(args.amount_eth, max_eth=max_payment_eth)
        wei = eth_to_wei(amount)
    except AmountError as exc:
        return ToolResult.failure(_TOOL, "INVALID_INPUT", str(exc))

    memo = args.memo
    if memo is not None:
        if any(ord(c) < 32 or ord(c) == 127 for c in memo):
            return ToolResult.failure(_TOOL, "INVALID_INPUT", "Memo contains control characters.")
        memo = memo or None

    return ToolResult.success(
        _TOOL,
        PaymentRequestData(
            network="sepolia",
            chain_id=SEPOLIA_CHAIN_ID,
            recipient=checked.normalized_address,
            amount_eth=format_decimal(amount),
            amount_wei=str(wei),
            erc681_uri=build_erc681_uri(checked.normalized_address, SEPOLIA_CHAIN_ID, wei),
            memo=memo,
        ),
    )
