"""Plan 23.4: smoke training on a GPU (load 0.6B, train two steps, save, reload, generate)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from payment_agent.settings import PROJECT_ROOT
from payment_agent.training.config import load_train_config

pytestmark = pytest.mark.gpu


def test_train_two_steps_and_reload(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    if not (PROJECT_ROOT / "data" / "generated" / "sft_train.jsonl").exists():
        pytest.skip("run `make data`")

    from payment_agent.training.trainer import run_training

    cfg = load_train_config(PROJECT_ROOT / "configs" / "train_smoke.yaml")
    cfg = cfg.model_copy(update={"output_root": tmp_path, "quantization": "4bit"})
    run_dir = run_training(cfg, run_id="gpu-smoke")

    assert (run_dir / "adapter" / "adapter_config.json").exists()
    assert (run_dir / "manifest.json").exists()
    check = json.loads((run_dir / "manifest.json").read_text())["post_train_check"]
    assert check is not None and isinstance(check["raw"], str) and check["raw"]
    assert json.loads((run_dir / "manifest.json").read_text())["resolved"]["quantized_4bit"]
