"""Live Sepolia checks. Skipped unless SEPOLIA_RPC_URL is set; run with `make test-live`.

Optional: PAYMENT_AGENT_LIVE_TX_HASH (a stable Sepolia transaction hash) enables the lookup test.
"""

from __future__ import annotations

import os

import pytest

from payment_agent.providers.sepolia import Web3SepoliaProvider
from payment_agent.settings import SEPOLIA_CHAIN_ID
from payment_agent.tools.registry import ToolRegistry

pytestmark = pytest.mark.live
RPC = os.environ.get("SEPOLIA_RPC_URL")
# A well-known public address; only its balance is read.
KNOWN_ADDRESS = "0x0000000000000000000000000000000000000000"


@pytest.fixture(scope="module")
def provider() -> Web3SepoliaProvider:
    if not RPC:
        pytest.skip("SEPOLIA_RPC_URL not set")
    return Web3SepoliaProvider(RPC)


def test_chain_id_is_sepolia(provider: Web3SepoliaProvider) -> None:
    assert provider.chain_id == SEPOLIA_CHAIN_ID
    provider.verify_chain()


def test_latest_block_and_gas_price(provider: Web3SepoliaProvider) -> None:
    assert provider.get_latest_block_number() > 0
    assert provider.get_gas_price().gas_price_wei > 0


def test_balance_query(provider: Web3SepoliaProvider) -> None:
    result = ToolRegistry(provider).execute(
        "get_native_balance", {"address": KNOWN_ADDRESS, "network": "sepolia"}
    )
    assert result.ok and result.data is not None and int(result.data["balance_wei"]) >= 0


def test_unknown_transaction_is_not_found(provider: Web3SepoliaProvider) -> None:
    result = ToolRegistry(provider).execute(
        "lookup_transaction", {"tx_hash": "0x" + "00" * 31 + "01", "network": "sepolia"}
    )
    assert result.ok and result.data is not None and result.data["found"] is False


def test_known_transaction_lookup(provider: Web3SepoliaProvider) -> None:
    tx_hash = os.environ.get("PAYMENT_AGENT_LIVE_TX_HASH")
    if not tx_hash:
        pytest.skip("PAYMENT_AGENT_LIVE_TX_HASH not set")
    result = ToolRegistry(provider).execute(
        "lookup_transaction", {"tx_hash": tx_hash, "network": "sepolia"}
    )
    assert result.ok and result.data is not None and result.data["found"] is True
