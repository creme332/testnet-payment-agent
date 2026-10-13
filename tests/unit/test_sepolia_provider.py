"""Web3SepoliaProvider against a fake web3 object (no network)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import requests
from web3.exceptions import TransactionNotFound

from payment_agent.providers.sepolia import Web3SepoliaProvider, map_exception
from payment_agent.schemas.provider import ProviderError
from payment_agent.settings import SEPOLIA_CHAIN_ID
from payment_agent.tools.registry import ToolRegistry

FROM = "0x409b719A9Ead9CC9eD190AB9541b2a6c688Be7d7"
TO = "0xC1a894AAA61B99200426D140fE96f51d9AA21eBA"
HASH = "0x" + "ab" * 32


class FakeEth:
    def __init__(self, **kw: Any) -> None:
        self.chain_id = kw.get("chain_id", SEPOLIA_CHAIN_ID)
        self.block_number = kw.get("block_number", 1000)
        self.gas_price = kw.get("gas_price", 2_000_000_000)
        self.tx = kw.get("tx")
        self.receipt = kw.get("receipt")
        self.fail_times = kw.get("fail_times", 0)
        self.fail_with: Exception = kw.get("fail_with", requests.exceptions.ConnectionError("boom"))
        self.calls = 0

    def _maybe_fail(self) -> None:
        self.calls += 1
        if self.calls <= self.fail_times:
            raise self.fail_with

    def get_balance(self, address: str, block_identifier: int | None = None) -> int:
        self._maybe_fail()
        return 5 * 10**18

    def get_transaction(self, tx_hash: str) -> Any:
        self._maybe_fail()
        if self.tx is None:
            raise TransactionNotFound("nope")
        return self.tx

    def get_transaction_receipt(self, tx_hash: str) -> Any:
        if self.receipt is None:
            raise TransactionNotFound("no receipt")
        return self.receipt


def make(**kw: Any) -> Web3SepoliaProvider:
    return Web3SepoliaProvider(
        "https://rpc.example/key-SECRET-123", w3=SimpleNamespace(eth=FakeEth(**kw)), max_attempts=3
    )


def tx(**over: Any) -> dict[str, Any]:
    base = {
        "from": FROM.lower(),
        "to": TO.lower(),
        "value": 10**16,
        "input": "0x",
        "blockNumber": 990,
    }
    return {**base, **over}


def test_wrong_chain_id_blocks_startup() -> None:
    with pytest.raises(ProviderError) as err:
        make(chain_id=1)
    assert err.value.code == "WRONG_NETWORK" and not err.value.retryable


def test_url_is_redacted_and_provider_is_read_only() -> None:
    provider = make()
    assert "SECRET" not in provider.redacted_url
    public = {n for n in dir(provider) if not n.startswith("_")}
    assert {"get_transaction", "get_balance", "get_gas_price", "get_latest_block_number"} <= public
    assert not {
        n
        for n in public
        if any(w in n for w in ("send", "sign", "broadcast", "account", "transfer"))
    }


def test_successful_transfer_normalised() -> None:
    receipt = {"status": 1, "gasUsed": 21000, "effectiveGasPrice": 1_500_000_000}
    provider = make(tx=tx(), receipt=receipt)
    result = provider.get_transaction(HASH)
    assert result.status == "success" and result.transaction_kind == "native_transfer"
    assert result.from_address == FROM and result.to_address == TO
    assert result.value_wei == 10**16 and result.gas_used == 21000
    assert result.block_number == 990 and result.input_data_present is False


def test_reverted_pending_creation_and_contract_call() -> None:
    reverted = make(tx=tx(), receipt={"status": 0, "gasUsed": 50000, "effectiveGasPrice": 1})
    assert reverted.get_transaction(HASH).status == "reverted"
    pending = make(tx=tx(blockNumber=None)).get_transaction(HASH)
    assert pending.status == "pending" and pending.gas_used is None and pending.block_number is None
    creation = make(
        tx=tx(to=None, input="0x6080"), receipt={"status": 1, "gasUsed": 9, "effectiveGasPrice": 1}
    )
    assert creation.get_transaction(HASH).transaction_kind == "contract_creation"
    call = make(
        tx=tx(input=bytes.fromhex("a9059cbb")),
        receipt={"status": 1, "gasUsed": 9, "effectiveGasPrice": 1},
    )
    assert call.get_transaction(HASH).transaction_kind == "contract_interaction"


def test_not_found_is_a_normal_result_and_not_retried() -> None:
    provider = make(tx=None)
    result = provider.get_transaction(HASH)
    assert result.found is False and result.status == "not_found"
    assert provider._w3.eth.calls == 1


def test_receipt_missing_for_mined_tx_is_reported_as_pending() -> None:
    result = make(tx=tx(), receipt=None).get_transaction(HASH)
    assert result.status == "pending" and result.assumptions


def test_transient_errors_are_retried_then_succeed() -> None:
    provider = make(tx=tx(blockNumber=None), fail_times=2)
    assert provider.get_transaction(HASH).status == "pending"
    assert provider._w3.eth.calls == 3


def test_transient_errors_stop_after_max_attempts() -> None:
    provider = make(tx=tx(), fail_times=99, fail_with=requests.exceptions.Timeout("slow"))
    with pytest.raises(ProviderError) as err:
        provider.get_transaction(HASH)
    assert err.value.code == "RPC_TIMEOUT" and err.value.retryable
    assert provider._w3.eth.calls == 3


def test_malformed_response_maps_to_response_error_without_leaking() -> None:
    provider = make(tx={"LEAKME": True})
    with pytest.raises(ProviderError) as err:
        provider.get_transaction(HASH)
    assert err.value.code == "RPC_RESPONSE_ERROR"
    assert "LEAKME" not in err.value.message


def test_input_validation_never_reaches_rpc() -> None:
    provider = make()
    with pytest.raises(ProviderError) as err:
        provider.get_transaction("0x1234")
    assert err.value.code == "INVALID_INPUT"
    with pytest.raises(ProviderError):
        provider.get_balance("not-an-address")


def test_balance_and_gas() -> None:
    provider = make()
    balance = provider.get_balance(FROM)
    assert balance.balance_wei == 5 * 10**18 and balance.block_number == 1000
    gas = provider.get_gas_price()
    assert gas.gas_price_wei == 2_000_000_000 and gas.block_number == 1000


def test_error_code_mapping() -> None:
    assert map_exception(requests.exceptions.ConnectionError()).code == "RPC_UNAVAILABLE"
    assert map_exception(requests.exceptions.Timeout()).code == "RPC_TIMEOUT"
    assert map_exception(KeyError("x")).code == "RPC_RESPONSE_ERROR"


def test_tools_work_through_this_provider_and_surface_errors() -> None:
    receipt = {"status": 1, "gasUsed": 21000, "effectiveGasPrice": 1_500_000_000}
    registry = ToolRegistry(make(tx=tx(), receipt=receipt))
    result = registry.execute("lookup_transaction", {"tx_hash": HASH, "network": "sepolia"})
    assert result.ok and result.data and result.data["status"] == "success"
    assert (
        result.data["fee_wei"] == str(21000 * 1_500_000_000) and result.data["confirmations"] == 11
    )

    down = ToolRegistry(make(tx=tx(), fail_times=99))
    failed = down.execute("lookup_transaction", {"tx_hash": HASH, "network": "sepolia"})
    assert not failed.ok and failed.error and failed.error.code == "RPC_UNAVAILABLE"
    assert "boom" not in failed.error.message
