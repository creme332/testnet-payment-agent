"""lookup_transaction."""

from __future__ import annotations

from payment_agent.providers.base import confirmations
from payment_agent.schemas.provider import ChainProvider
from payment_agent.schemas.tools import LookupTransactionArgs, ToolResult, TransactionData
from payment_agent.units import wei_to_eth_str


def lookup_transaction(args: LookupTransactionArgs, provider: ChainProvider) -> ToolResult:
    tx = provider.get_transaction(args.tx_hash)
    base = {"network": "sepolia", "chain_id": provider.chain_id, "tx_hash": args.tx_hash}

    if not tx.found:
        return ToolResult.success(
            "lookup_transaction",
            TransactionData(found=False, status="not_found", **base),
        )

    fee_wei: int | None = None
    if tx.gas_used is not None and tx.effective_gas_price_wei is not None:
        fee_wei = tx.gas_used * tx.effective_gas_price_wei

    conf: int | None
    if tx.block_number is None:
        conf = 0
    else:
        conf = confirmations(provider.get_latest_block_number(), tx.block_number)

    data = TransactionData(
        found=True,
        status=tx.status,
        from_address=tx.from_address,
        to_address=tx.to_address,
        value_wei=None if tx.value_wei is None else str(tx.value_wei),
        value_eth=None if tx.value_wei is None else wei_to_eth_str(tx.value_wei),
        block_number=tx.block_number,
        confirmations=conf,
        gas_used=None if tx.gas_used is None else str(tx.gas_used),
        effective_gas_price_wei=(
            None if tx.effective_gas_price_wei is None else str(tx.effective_gas_price_wei)
        ),
        fee_wei=None if fee_wei is None else str(fee_wei),
        fee_eth=None if fee_wei is None else wei_to_eth_str(fee_wei),
        input_data_present=tx.input_data_present,
        transaction_kind=tx.transaction_kind,
        assumptions=tx.assumptions,
        **base,
    )
    return ToolResult.success("lookup_transaction", data)
