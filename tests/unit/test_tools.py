from __future__ import annotations

from decimal import Decimal

import pytest

from payment_agent.schemas.provider import ProviderError
from payment_agent.settings import redact_rpc_url
from payment_agent.tools.address import check_address
from payment_agent.tools.registry import ToolRegistry
from tests.conftest import tx_hash_for

ALICE_LOWER = "0x0fe78b1495095cf7102a9a2417270014c142b177"
ALICE = "0x0FE78B1495095cF7102a9a2417270014c142B177"


def test_exactly_five_tools(registry: ToolRegistry) -> None:
    assert len(registry.tool_names) == 5


def test_address_variants() -> None:
    ok = check_address(ALICE_LOWER)
    assert ok.valid and ok.normalized_address == ALICE and ok.input_was_checksum_valid is None
    good = check_address(ALICE)
    assert good.valid and good.input_was_checksum_valid is True
    bad_case = check_address(ALICE.replace("0F", "0f"))
    assert not bad_case.valid and bad_case.input_was_checksum_valid is False
    assert bad_case.normalized_address is None
    for text in [
        "0x123",
        ALICE_LOWER[2:],
        "0x" + "g" * 40,
        ALICE_LOWER + "00",
        "0X" + ALICE_LOWER[2:],
    ]:
        assert not check_address(text).valid


def test_address_tool_envelope(registry: ToolRegistry) -> None:
    res = registry.execute("validate_evm_address", {"address": f"  {ALICE_LOWER} "})
    assert res.ok and res.data is not None and res.data["normalized_address"] == ALICE
    too_long = registry.execute("validate_evm_address", {"address": "0x" + "a" * 200})
    assert not too_long.ok and too_long.error and too_long.error.code == "INVALID_INPUT"


def test_transaction_success(registry: ToolRegistry, chain_state: dict) -> None:
    h = tx_hash_for(chain_state, "success", input_data_present=False)
    res = registry.execute("lookup_transaction", {"tx_hash": h, "network": "sepolia"})
    d = res.data
    assert res.ok and d is not None
    assert d["status"] == "success" and d["transaction_kind"] == "native_transfer"
    assert d["value_eth"] == "0.02" and d["fee_wei"] == str(21000 * 1_500_000_000)
    assert d["fee_eth"] == "0.0000315"
    assert d["confirmations"] == 1_234_567 - 1_234_553 + 1
    assert d["chain_id"] == 11155111 and d["network"] == "sepolia"


def test_transaction_variants(registry: ToolRegistry, chain_state: dict) -> None:
    def look(h: str) -> dict:
        res = registry.execute(
            "lookup_transaction", {"tx_hash": h.upper().replace("0X", "0x"), "network": "sepolia"}
        )
        assert res.ok and res.data
        return res.data

    assert look(tx_hash_for(chain_state, "reverted"))["status"] == "reverted"
    pending = look(tx_hash_for(chain_state, "pending"))
    assert (
        pending["status"] == "pending"
        and pending["fee_wei"] is None
        and pending["confirmations"] == 0
    )
    kinds = {
        look(h)["transaction_kind"]
        for h, t in chain_state["transactions"].items()
        if t["status"] == "success"
    }
    assert kinds == {"native_transfer", "contract_interaction", "contract_creation"}
    missing = look(chain_state["not_found_tx_hash"])
    assert missing["found"] is False and missing["status"] == "not_found"


@pytest.mark.parametrize("bad", ["0x12", "hello", "0x" + "z" * 64, ""])
def test_transaction_bad_hash(registry: ToolRegistry, bad: str) -> None:
    res = registry.execute("lookup_transaction", {"tx_hash": bad, "network": "sepolia"})
    assert not res.ok and res.error and res.error.code == "INVALID_INPUT"


def test_mainnet_rejected(registry: ToolRegistry) -> None:
    for net in ["mainnet", "mock", "ethereum"]:
        res = registry.execute("get_native_balance", {"address": ALICE, "network": net})
        assert not res.ok
    assert not registry.execute("estimate_native_transfer_fee", {"network": "mainnet"}).ok


def test_balance(registry: ToolRegistry, chain_state: dict) -> None:
    res = registry.execute("get_native_balance", {"address": ALICE_LOWER, "network": "sepolia"})
    assert res.data and res.data["address"] == ALICE
    assert res.data["balance_eth"] == "1.25" and res.data["is_testnet_asset"] is True
    zero = registry.execute(
        "get_native_balance", {"address": chain_state["addresses"]["bob"], "network": "sepolia"}
    )
    assert zero.data and zero.data["balance_wei"] == "0" and zero.data["balance_eth"] == "0"
    bad = registry.execute("get_native_balance", {"address": "0x1", "network": "sepolia"})
    assert not bad.ok and bad.error and bad.error.code == "INVALID_INPUT"


def test_fee(registry: ToolRegistry) -> None:
    res = registry.execute("estimate_native_transfer_fee", {"network": "sepolia"})
    assert res.data
    assert res.data["gas_limit"] == "21000" and res.data["estimated_fee_wei"] == "31500000000000"
    assert res.data["estimated_fee_eth"] == "0.0000315" and res.data["assumptions"]


def test_payment_request(registry: ToolRegistry) -> None:
    res = registry.execute(
        "create_payment_request",
        {
            "recipient": ALICE_LOWER,
            "amount_eth": ".02",
            "network": "sepolia",
            "memo": " demo subscription ",
        },
    )
    assert res.ok and res.data
    assert res.data["erc681_uri"] == f"ethereum:{ALICE}@11155111?value=20000000000000000"
    assert res.data["amount_eth"] == "0.02" and res.data["memo"] == "demo subscription"
    assert res.data["signed"] is False and res.data["broadcast"] is False
    assert "memo" not in res.data["erc681_uri"] and "demo" not in res.data["erc681_uri"]


@pytest.mark.parametrize(
    "amount", ["0", "-1", "abc", "1001", "0.0000000000000000001", "NaN", 0.02, 5]
)
def test_payment_request_bad_amount(registry: ToolRegistry, amount: object) -> None:
    res = registry.execute(
        "create_payment_request", {"recipient": ALICE, "amount_eth": amount, "network": "sepolia"}
    )
    assert not res.ok and res.error and res.error.code == "INVALID_INPUT"


def test_payment_request_other_rejections(registry: ToolRegistry) -> None:
    base = {"amount_eth": "1", "network": "sepolia"}
    assert not registry.execute("create_payment_request", {**base, "recipient": "0xabc"}).ok
    assert not registry.execute(
        "create_payment_request", {**base, "recipient": ALICE, "memo": "x" * 121}
    ).ok
    assert not registry.execute(
        "create_payment_request", {**base, "recipient": ALICE, "memo": "a\nb"}
    ).ok
    assert not registry.execute(
        "create_payment_request", {**base, "recipient": ALICE, "extra": 1}
    ).ok


def test_unknown_tool_and_extra_args(registry: ToolRegistry) -> None:
    unknown = registry.execute("send_transaction", {})
    assert unknown.error and unknown.error.code == "UNKNOWN_TOOL"
    extra = registry.execute("estimate_native_transfer_fee", {"network": "sepolia", "to": "x"})
    assert not extra.ok


def test_provider_error_mapping(provider) -> None:
    def boom(_: str):
        raise ProviderError("RPC_TIMEOUT", "timed out", retryable=True)

    provider.get_balance = boom  # type: ignore[method-assign]
    res = ToolRegistry(provider, Decimal("1000")).execute(
        "get_native_balance", {"address": ALICE, "network": "sepolia"}
    )
    assert res.error and res.error.code == "RPC_TIMEOUT" and res.error.retryable


def test_unexpected_exception_is_not_leaked(provider) -> None:
    def boom() -> int:
        raise RuntimeError("secret stack detail")

    provider.get_gas_price = boom  # type: ignore[method-assign]
    res = ToolRegistry(provider).execute("estimate_native_transfer_fee", {"network": "sepolia"})
    assert res.error and res.error.code == "INTERNAL_ERROR" and "secret" not in res.to_json()


def test_envelope_is_json_serializable(registry: ToolRegistry) -> None:
    import json

    res = registry.execute("estimate_native_transfer_fee", {"network": "sepolia"})
    assert json.loads(res.to_json())["ok"] is True


def test_rpc_url_redaction() -> None:
    assert "abc123" not in redact_rpc_url("https://user:pw@sepolia.example.com/v3/abc123?k=abc123")
    assert redact_rpc_url("https://sepolia.example.com/v3/abc123").startswith(
        "https://sepolia.example.com"
    )
    assert redact_rpc_url("garbage") == "<redacted-rpc-url>"
