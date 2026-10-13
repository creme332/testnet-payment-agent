"""get_native_balance."""

from __future__ import annotations

from payment_agent.schemas.provider import ChainProvider
from payment_agent.schemas.tools import BalanceData, GetBalanceArgs, ToolResult
from payment_agent.tools.address import check_address
from payment_agent.units import wei_to_eth_str


def get_native_balance(args: GetBalanceArgs, provider: ChainProvider) -> ToolResult:
    checked = check_address(args.address)
    if not checked.valid or checked.normalized_address is None:
        return ToolResult.failure(
            "get_native_balance", "INVALID_INPUT", "The supplied value is not a valid EVM address."
        )
    result = provider.get_balance(checked.normalized_address)
    return ToolResult.success(
        "get_native_balance",
        BalanceData(
            network="sepolia",
            chain_id=provider.chain_id,
            address=checked.normalized_address,
            balance_wei=str(result.balance_wei),
            balance_eth=wei_to_eth_str(result.balance_wei),
            block_number=result.block_number,
        ),
    )
