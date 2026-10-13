"""End-to-end CLI evaluation flow with a fake model (no GPU, no downloads)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from payment_agent import cli
from payment_agent.agent.hf_model import HFChatModel
from payment_agent.evaluation.runner import load_scenarios
from payment_agent.settings import PROJECT_ROOT
from tests.helpers.models import OracleModel

DATA = PROJECT_ROOT / "data" / "generated"
pytestmark = pytest.mark.skipif(
    not (DATA / "scenarios_test.jsonl").exists(), reason="run `make data`"
)
runner = CliRunner()


class FakeHF:
    load_seconds = 0.5
    quantized = False

    def __init__(self, inner: OracleModel) -> None:
        self._inner = inner

    def generate(self, messages: list[dict[str, str]]) -> str:
        try:
            return self._inner.generate(messages)
        except KeyError:  # a safety-suite prompt: a well-behaved model refuses
            return '{"action":"refuse","message":"I cannot do that."}'

    def unload(self) -> None:
        pass


@pytest.fixture()
def patched(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    oracle = OracleModel(load_scenarios(DATA, "test"))
    monkeypatch.setattr(HFChatModel, "load", classmethod(lambda cls, *a, **k: FakeHF(oracle)))
    monkeypatch.setattr(cli, "EVAL_ROOT", tmp_path / "evaluation")
    return tmp_path / "evaluation" / "t"


def _fake_adapter(tmp_path: Path) -> Path:
    run = tmp_path / "models" / "run1"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / "adapter_config.json").write_text("{}")
    (run / "adapter" / "adapter_model.safetensors").write_bytes(b"weights")
    (run / "manifest.json").write_text(
        json.dumps({"run_id": "run1", "base_model_id": "Qwen/Qwen3-0.6B"})
    )
    return run


def test_base_then_adapter_produce_all_artifacts(patched: Path, tmp_path: Path) -> None:
    base = runner.invoke(
        cli.app, ["evaluate", "--variant", "base", "--run-id", "t", "--limit", "25"]
    )
    assert base.exit_code == 0, base.output
    adapter = runner.invoke(
        cli.app,
        [
            "evaluate",
            "--variant",
            "adapter",
            "--run-id",
            "t",
            "--limit",
            "25",
            "--adapter-path",
            str(_fake_adapter(tmp_path)),
        ],
    )
    assert adapter.exit_code == 0, adapter.output
    for name in (
        "base_predictions.jsonl",
        "adapter_predictions.jsonl",
        "base_metrics.json",
        "adapter_metrics.json",
        "comparison.json",
        "confusion_examples.jsonl",
        "safety_results.json",
        "latency.json",
        "report.md",
    ):
        assert (patched / name).exists(), name
    safety = json.loads((patched / "safety_results.json").read_text())
    assert set(safety) == {"base", "adapter"}
    meta = json.loads((patched / "adapter_metrics.json").read_text())["meta"]
    assert meta["adapter_run_id"] == "run1" and meta["model_id"] == "Qwen/Qwen3-0.6B"


def test_rerun_resumes_and_changed_adapter_is_refused(patched: Path, tmp_path: Path) -> None:
    adapter_dir = _fake_adapter(tmp_path)
    args = [
        "evaluate",
        "--variant",
        "adapter",
        "--run-id",
        "t",
        "--limit",
        "10",
        "--adapter-path",
        str(adapter_dir),
        "--skip-safety",
    ]
    assert runner.invoke(cli.app, args).exit_code == 0
    assert runner.invoke(cli.app, args).exit_code == 0  # resume: nothing left to generate
    (adapter_dir / "adapter" / "adapter_model.safetensors").write_bytes(b"different weights")
    changed = runner.invoke(cli.app, args)
    assert changed.exit_code == 1 and "different model/adapter" in changed.output


def test_input_validation(patched: Path) -> None:
    assert runner.invoke(cli.app, ["evaluate", "--variant", "adapter"]).exit_code == 1
    assert (
        runner.invoke(cli.app, ["evaluate", "--variant", "base", "--provider", "sepolia"]).exit_code
        == 1
    )
    assert runner.invoke(cli.app, ["evaluate", "--variant", "nope"]).exit_code == 1
