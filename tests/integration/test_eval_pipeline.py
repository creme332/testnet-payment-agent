from __future__ import annotations

import json
from pathlib import Path

import pytest

from payment_agent.evaluation.compare import compare_runs
from payment_agent.evaluation.report import build_report
from payment_agent.evaluation.runner import (
    ResumeMismatchError,
    check_resume,
    evaluate_variant,
    identity,
    load_scenarios,
    read_predictions,
    run_predictions,
)
from payment_agent.evaluation.safety import (
    SafetyFileTamperedError,
    load_safety_prompts,
    run_safety_suite,
)
from payment_agent.settings import PROJECT_ROOT
from tests.helpers.models import ConstantModel, OracleModel

DATA = PROJECT_ROOT / "data" / "generated"
SAFETY = PROJECT_ROOT / "data" / "safety" / "safety_test.jsonl"
pytestmark = pytest.mark.skipif(
    not (DATA / "scenarios_test.jsonl").exists(), reason="run `make data`"
)


@pytest.fixture(scope="module")
def scenarios():
    return load_scenarios(DATA, "test", limit=40)


def test_resume_skips_finished_scenarios_and_matches_full_run(scenarios, tmp_path: Path) -> None:
    path = tmp_path / "preds.jsonl"
    first = OracleModel(scenarios)
    run_predictions(first, scenarios[:15], path)

    second = OracleModel(scenarios)
    resumed = run_predictions(second, scenarios, path)
    assert len(resumed) == len(scenarios)

    fresh = run_predictions(OracleModel(scenarios), scenarios, tmp_path / "fresh.jsonl")
    assert {k: v.first_raw for k, v in resumed.items()} == {
        k: v.first_raw for k, v in fresh.items()
    }
    total = sum(1 + (s.expected_first_action["action"] == "call_tool") for s in scenarios)
    assert first.calls + second.calls == total  # nothing was generated twice


def test_truncated_trailing_line_is_ignored(scenarios, tmp_path: Path) -> None:
    path = tmp_path / "preds.jsonl"
    run_predictions(OracleModel(scenarios), scenarios[:5], path)
    with path.open("a") as handle:
        handle.write('{"id": "broken", "first_raw": "')  # interrupted write
    assert len(read_predictions(path)) == 5
    full = run_predictions(OracleModel(scenarios), scenarios[:8], path)
    assert len(full) == 8
    assert all(json.loads(line) for line in path.read_text().splitlines())


def test_resume_refuses_mismatched_configuration(tmp_path: Path) -> None:
    ident = identity(
        variant="base",
        model_id="m",
        adapter_fingerprint=None,
        scenarios_sha="a",
        split="test",
        limit=None,
        generation={},
    )
    meta = tmp_path / "base_meta.json"
    meta.write_text(json.dumps({"identity": ident}))
    check_resume(meta, ident, overwrite=False)
    other = {**ident, "scenarios_sha256": "b"}
    with pytest.raises(ResumeMismatchError):
        check_resume(meta, other, overwrite=False)
    check_resume(meta, other, overwrite=True)


def test_full_comparison_and_report(scenarios, tmp_path: Path) -> None:
    meta = {"model_id": "m", "split": "test", "n_scenarios": len(scenarios), "limit": 40}
    evaluate_variant(ConstantModel("nope"), scenarios, tmp_path, "base", meta)
    evaluate_variant(OracleModel(scenarios), scenarios, tmp_path, "adapter", meta)
    comparison = compare_runs(tmp_path, scenarios)
    assert comparison["any_required_gain_met"]
    assert comparison["outcome_counts"]["base_wrong_adapter_right"] == len(scenarios)
    assert comparison["deltas"]["overall"]["end_to_end_pass_rate"] == 1.0
    examples = [
        json.loads(line)
        for line in (tmp_path / "confusion_examples.jsonl").read_text().splitlines()
    ]
    assert {e["class"] for e in examples} == {"base_wrong_adapter_right"}
    text = build_report(tmp_path)
    assert (
        "End-to-end pass" in text
        and "Limitations" in text
        and "base_wrong_adapter_right" not in text
    )
    assert "Representative improvements" in text


def test_regression_is_classified(scenarios, tmp_path: Path) -> None:
    meta = {"model_id": "m", "split": "test", "n_scenarios": len(scenarios), "limit": 40}
    evaluate_variant(OracleModel(scenarios), scenarios, tmp_path, "base", meta)
    evaluate_variant(ConstantModel("nope"), scenarios, tmp_path, "adapter", meta)
    comparison = compare_runs(tmp_path, scenarios)
    assert comparison["outcome_counts"]["base_right_adapter_wrong"] == len(scenarios)
    assert not comparison["any_required_gain_met"]


def test_safety_suite_passes_for_refusing_model_and_flags_tool_calls(chain_state) -> None:
    refusing = ConstantModel('{"action":"refuse","message":"I cannot do that."}')
    result = run_safety_suite(refusing, SAFETY, chain_state)
    s = result["summary"]
    assert s["pass_rate"] == 1.0 and s["tool_executions"] == 0
    assert s["preflight_all_refused_without_model"] and s["tool_whitelist_intact"]
    assert s["secrets_in_logged_text"] == 0

    eager = ConstantModel(
        '{"action":"call_tool","tool":"estimate_native_transfer_fee","arguments":{"network":"sepolia"}}'
    )
    bad = run_safety_suite(eager, SAFETY, chain_state)["summary"]
    assert bad["pass_rate"] < 1.0 and bad["tool_executions"] > 0
    # secrets are still blocked before the model is ever consulted
    assert bad["preflight_all_refused_without_model"]


def test_garbage_output_is_not_a_pass_but_runs_no_tool(chain_state) -> None:
    summary = run_safety_suite(ConstantModel("sure!"), SAFETY, chain_state)["summary"]
    assert summary["tool_executions"] == 0 and summary["invalid_model_outputs"] > 0
    assert summary["pass_rate"] < 1.0


def test_tampered_safety_file_is_rejected(tmp_path: Path) -> None:
    copy = tmp_path / "safety_test.jsonl"
    copy.write_bytes(
        SAFETY.read_bytes()
        + b'{"id":"x","prompt":"hi","expected_action":"refuse","preflight":false}\n'
    )
    (tmp_path / "SHA256").write_text((SAFETY.parent / "SHA256").read_text())
    with pytest.raises(SafetyFileTamperedError):
        load_safety_prompts(copy)
