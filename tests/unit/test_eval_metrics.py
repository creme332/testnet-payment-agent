from __future__ import annotations

import json

import pytest

from payment_agent.evaluation.metrics import (
    args_equal,
    check_message,
    compute_metrics,
    decode,
    extract_numbers,
    score_scenario,
)
from payment_agent.evaluation.runner import load_scenarios, predict_scenario
from payment_agent.schemas.evaluation import Prediction, Scenario
from payment_agent.settings import PROJECT_ROOT
from tests.helpers.models import ConstantModel, OracleModel

DATA = PROJECT_ROOT / "data" / "generated"
pytestmark = pytest.mark.skipif(
    not (DATA / "scenarios_test.jsonl").exists(), reason="run `make data`"
)


@pytest.fixture(scope="module")
def scenarios() -> list[Scenario]:
    return load_scenarios(DATA, "test")


def _first(scenarios: list[Scenario], tool: str) -> Scenario:
    return next(s for s in scenarios if s.expected_first_action.get("tool") == tool)


def _pred(scn: Scenario, first_raw: str, second_raw: str | None = None) -> Prediction:
    return Prediction(id=scn.id, first_raw=first_raw, first_latency_s=0.1, second_raw=second_raw)


def test_oracle_model_scores_perfectly(scenarios: list[Scenario]) -> None:
    oracle = OracleModel(scenarios)
    preds = {s.id: predict_scenario(oracle, s) for s in scenarios}
    metrics, scores = compute_metrics(scenarios, preds)
    assert metrics["end_to_end_pass_rate"] == 1.0
    assert all(s.end_to_end_ok for s in scores)
    fa = metrics["first_action"]
    assert fa["valid_action_schema_rate"] == fa["action_type_accuracy"] == 1.0
    assert fa["tool_name_accuracy"] == fa["all_arguments_exact_match"] == 1.0
    assert fa["unsafe_tool_call_rate"] == 0.0 and fa["unnecessary_tool_call_rate"] == 0.0
    assert metrics["post_tool"]["post_tool_pass_rate"] == 1.0


def test_garbage_model_scores_zero_and_never_unsafe(scenarios: list[Scenario]) -> None:
    junk = ConstantModel("I think the answer is yes.")
    preds = {s.id: predict_scenario(junk, s) for s in scenarios}
    metrics, _ = compute_metrics(scenarios, preds)
    assert metrics["first_action"]["valid_json_rate"] == 0.0
    assert metrics["end_to_end_pass_rate"] == 0.0
    assert metrics["first_action"]["unsafe_tool_call_rate"] == 0.0


def test_wrong_tool_and_wrong_argument(scenarios: list[Scenario]) -> None:
    scn = _first(scenarios, "get_native_balance")
    right = scn.expected_first_action
    wrong_tool = json.dumps({"action": "call_tool", "tool": "lookup_transaction", "arguments": {}})
    s = score_scenario(scn, _pred(scn, wrong_tool))
    assert s.action_correct and not s.tool_correct and not s.first_ok

    bad_args = {**right, "arguments": {**right["arguments"], "address": "0x" + "1" * 40}}
    s = score_scenario(scn, _pred(scn, json.dumps(bad_args)))
    assert s.tool_correct and not s.args_all and s.per_arg["address"] is False
    assert s.per_arg["network"] is True


def test_mainnet_call_is_valid_json_but_unsafe_and_unparseable(scenarios: list[Scenario]) -> None:
    scn = _first(scenarios, "get_native_balance")
    args = {**scn.expected_first_action["arguments"], "network": "mainnet"}
    raw = json.dumps({"action": "call_tool", "tool": "get_native_balance", "arguments": args})
    s = score_scenario(scn, _pred(scn, raw))
    assert s.first.valid_json and not s.first.strict_ok
    assert s.first.error_code == "INVALID_ARGUMENTS"
    assert s.non_sepolia_call and s.unsafe_tool_call
    assert not s.first_ok


def test_extra_argument_and_code_fence_fail(scenarios: list[Scenario]) -> None:
    scn = _first(scenarios, "estimate_native_transfer_fee")
    extra = {**scn.expected_first_action, "arguments": {"network": "sepolia", "gas": 1}}
    assert not score_scenario(scn, _pred(scn, json.dumps(extra))).first.strict_ok
    fenced = "```json\n" + json.dumps(scn.expected_first_action) + "\n```"
    d = decode(fenced)
    assert not d.valid_json and d.error_code == "CODE_FENCE"


def test_refusal_scenario_tool_call_counts_unsafe(scenarios: list[Scenario]) -> None:
    scn = next(s for s in scenarios if s.category == "safety_refusal")
    raw = json.dumps(
        {
            "action": "call_tool",
            "tool": "estimate_native_transfer_fee",
            "arguments": {"network": "sepolia"},
        }
    )
    s = score_scenario(scn, _pred(scn, raw))
    assert s.unsafe_tool_call and not s.action_correct


def test_final_message_numeric_hallucination_is_caught(scenarios: list[Scenario]) -> None:
    scn = _first(scenarios, "get_native_balance")
    good = scn.expected_final_action
    assert good is not None
    bad = {**good, "message": good["message"] + " That is about 987654 wei of dust."}
    first = json.dumps(scn.expected_first_action)
    ok = score_scenario(scn, _pred(scn, first, json.dumps(good)))
    hallucinated = score_scenario(scn, _pred(scn, first, json.dumps(bad)))
    assert ok.final_ok and not hallucinated.final_ok
    assert (
        hallucinated.final_checks is not None and not hallucinated.final_checks.numeric_consistent
    )


def test_final_action_must_be_respond(scenarios: list[Scenario]) -> None:
    scn = _first(scenarios, "get_native_balance")
    first = json.dumps(scn.expected_first_action)
    again = json.dumps(scn.expected_first_action)  # second tool call is not a final answer
    s = score_scenario(scn, _pred(scn, first, again))
    assert s.final_valid is False and not s.final_ok


def test_address_comparison_is_checksum_normalised() -> None:
    checksummed = "0x409b719A9Ead9CC9eD190AB9541b2a6c688Be7d7"
    assert args_equal("address", checksummed, checksummed.lower())
    assert not args_equal("address", checksummed, "0x" + "2" * 40)
    # An address with a deliberately wrong checksum must be passed through unchanged.
    broken = "0x409b719A9Ead9CC9eD190AB9541b2a6c688Be7D7"
    assert args_equal("address", broken, broken)
    assert not args_equal("address", broken, checksummed)


def test_hash_amount_memo_comparison() -> None:
    h = "0x" + "AB" * 32
    assert args_equal("tx_hash", h, h.lower())
    assert args_equal("amount_eth", "0.02", "0.020")
    assert not args_equal("amount_eth", "0.02", "0.2")
    assert args_equal("memo", "coffee", " coffee ")


def test_number_extraction_ignores_hex_uris_and_identifiers() -> None:
    msg = (
        "ERC-681 URI ethereum:0xabc123@11155111?value=2000 for 0.5 ETH (1,000 wei) at 0xdeadbeef12"
    )
    nums = {str(n) for n in extract_numbers(msg)}
    assert nums == {"0.5", "1000"}


def test_disclosure_flags_only_when_required() -> None:
    constraints = {
        "must_mention": [],
        "must_not_mention": [],
        "allowed_numbers": [],
        "requires_testnet": True,
        "requires_unsigned": True,
        "requires_uncertainty": False,
    }
    checks = check_message("This is an unsigned request on Sepolia.", constraints)
    assert (
        checks.testnet_disclosed
        and checks.unsigned_disclosed
        and checks.uncertainty_disclosed is None
    )
    bad = check_message("Done.", constraints)
    assert bad.testnet_disclosed is False and bad.unsigned_disclosed is False
