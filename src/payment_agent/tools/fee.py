"""estimate_native_transfer_fee."""

from __future__ import annotations

from payment_agent.schemas.provider import ChainProvider
from payment_agent.schemas.tools import EstimateFeeArgs, FeeData, ToolResult
from payment_agent.units import wei_to_eth_str

NATIVE_TRANSFER_GAS = 21_000

ASSUMPTIONS = [
    "Simple native transfer to an externally owned account",
    "Uses current RPC gas price",
    "Actual fee may change before submission",
]


def estimate_native_transfer_fee(args: EstimateFeeArgs, provider: ChainProvider) -> ToolResult:
    gas = provider.get_gas_price()
    fee = NATIVE_TRANSFER_GAS * gas.gas_price_wei
    return ToolResult.success(
        "estimate_native_transfer_fee",
        FeeData(
            network="sepolia",
            chain_id=provider.chain_id,
            gas_limit=str(NATIVE_TRANSFER_GAS),
            gas_price_wei=str(gas.gas_price_wei),
            estimated_fee_wei=str(fee),
            estimated_fee_eth=wei_to_eth_str(fee),
            assumptions=list(ASSUMPTIONS),
            block_number=gas.block_number,
        ),
    )
