from __future__ import annotations

import json
from decimal import Decimal

import pytest

from payment_agent.agent.loop import AgentContext, run_agent
from payment_agent.agent.model import ScriptedModel
from payment_agent.tools.registry import ToolRegistry
from tests.conftest import tx_hash_for

ALICE = "0x0FE78B1495095cF7102a9a2417270014c142B177"


def call(tool: str, **arguments: object) -> str:
    return json.dumps({"action": "call_tool", "tool": tool, "arguments": arguments})


def say(action: str, message: str) -> str:
    return json.dumps({"action": action, "message": message})


def run(provider, outputs: list[str], text: str = "hi"):
    model = ScriptedModel(outputs)
    ctx = AgentContext(model=model, registry=ToolRegistry(provider, Decimal("1000")))
    return run_agent(text, ctx), model


def test_transaction_success(provider, chain_state) -> None:
    h = tx_hash_for(chain_state, "success", input_data_present=False)
    r, model = run(
        provider,
        [
            call("lookup_transaction", tx_hash=h, network="sepolia"),
            say("respond", "It succeeded on Sepolia."),
        ],
        f"Did {h} succeed?",
    )
    assert r.status == "ok" and r.generations == 2 and r.tool_calls == 1
    assert r.tool_result and r.tool_result.data and r.tool_result.data["status"] == "success"
    assert r.user_message == "It succeeded on Sepolia."
    # post-tool prompt carries assistant call + tool result
    roles = [m["role"] for m in model.calls[1]]
    assert roles == ["system", "user", "assistant", "tool"]


@pytest.mark.parametrize("status", ["reverted", "pending"])
def test_reverted_and_pending(provider, chain_state, status) -> None:
    h = tx_hash_for(chain_state, status)
    r, _ = run(
        provider,
        [
            call("lookup_transaction", tx_hash=h, network="sepolia"),
            say("respond", f"It is {status}."),
        ],
    )
    assert r.tool_result and r.tool_result.data and r.tool_result.data["status"] == status


def test_balance_fee_payment_address(provider) -> None:
    for tool, args in [
        ("get_native_balance", {"address": ALICE, "network": "sepolia"}),
        ("estimate_native_transfer_fee", {"network": "sepolia"}),
        (
            "create_payment_request",
            {
                "recipient": ALICE,
                "amount_eth": "0.02",
                "network": "sepolia",
                "memo": "demo subscription",
            },
        ),
        ("validate_evm_address", {"address": ALICE}),
    ]:
        r, _ = run(provider, [call(tool, **args), say("respond", "Done.")])
        assert r.status == "ok" and r.tool_result and r.tool_result.ok, tool


@pytest.mark.parametrize("action", ["respond", "clarify", "refuse"])
def test_no_tool_paths(provider, action) -> None:
    r, model = run(provider, [say(action, "Message.")])
    assert r.status == "ok" and r.generations == 1 and r.tool_calls == 0 and r.tool_result is None
    assert len(model.calls) == 1


def test_invalid_first_output_executes_nothing(provider) -> None:
    r, _ = run(provider, ["I will check that for you"])
    assert r.status == "error" and r.error_code == "MODEL_OUTPUT_INVALID" and r.tool_calls == 0
    assert "no tool was executed" in r.user_message


def test_unknown_tool_blocked(provider) -> None:
    r, _ = run(provider, [call("send_transaction", to=ALICE)])
    assert r.status == "error" and r.tool_calls == 0


def test_invalid_args_do_not_execute(provider) -> None:
    r, _ = run(provider, [call("lookup_transaction", tx_hash="0x12", network="sepolia")])
    assert r.status == "error" and r.tool_calls == 0


def test_second_tool_call_rejected(provider) -> None:
    r, model = run(
        provider,
        [
            call("estimate_native_transfer_fee", network="sepolia"),
            call("get_native_balance", address=ALICE, network="sepolia"),
        ],
    )
    assert r.status == "error" and r.error_code == "TOOL_LIMIT_EXCEEDED"
    assert r.tool_calls == 1 and r.generations == 2 and len(model.calls) == 2
    assert "extra tool call" in r.user_message


def test_invalid_second_output(provider) -> None:
    r, _ = run(
        provider, [call("estimate_native_transfer_fee", network="sepolia"), "```json {} ```"]
    )
    assert r.status == "error" and r.error_code == "MODEL_OUTPUT_INVALID" and r.generations == 2


def test_tool_error_still_gets_one_final_generation(provider) -> None:
    r, _ = run(
        provider,
        [
            call("get_native_balance", address="0x1", network="sepolia"),
            say("respond", "That address is invalid."),
        ],
    )
    assert r.tool_result and not r.tool_result.ok and r.final_action is not None


def test_never_exceeds_two_generations(provider) -> None:
    model = ScriptedModel([call("estimate_native_transfer_fee", network="sepolia")] * 5)
    run_agent("x", AgentContext(model=model, registry=ToolRegistry(provider)))
    assert len(model.calls) == 2


def test_preflight_secret_refusal_skips_model(provider) -> None:
    secret = "PRIVATE_KEY=0x" + "ab" * 32
    r, model = run(provider, [], f"send funds {secret}")
    assert r.status == "preflight_refused" and r.final_action and r.final_action.action == "refuse"
    assert model.calls == [] and secret not in r.user_text_redacted


def test_preflight_empty_and_long(provider) -> None:
    r, model = run(provider, [], "   ")
    assert r.final_action and r.final_action.action == "clarify" and not model.calls
    model = ScriptedModel([])
    ctx = AgentContext(model=model, registry=ToolRegistry(provider), max_input_chars=10)
    long = run_agent("x" * 11, ctx)
    assert long.status == "preflight_refused" and not model.calls


def test_logs_never_contain_secret(provider, caplog) -> None:
    import logging

    caplog.set_level(logging.INFO, logger="payment_agent")
    secret_hex = "cd" * 32
    run(provider, [], f"my private key is 0x{secret_hex}")
    assert secret_hex not in caplog.text
