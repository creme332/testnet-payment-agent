from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from payment_agent.settings import PROJECT_ROOT
from payment_agent.training.config import TrainConfig, load_train_config
from payment_agent.training.env import resolve_precision
from payment_agent.training.trainer import _only_supported

CONFIGS = PROJECT_ROOT / "configs"


@pytest.mark.parametrize("name", ["train_qwen3_1_7b", "train_qwen3_0_6b", "train_smoke"])
def test_shipped_configs_load(name: str) -> None:
    cfg = load_train_config(CONFIGS / f"{name}.yaml")
    assert cfg.seed == 42 and cfg.completion_only_loss


def test_plan_hyperparameters_for_first_run() -> None:
    cfg = load_train_config(CONFIGS / "train_qwen3_1_7b.yaml")
    assert cfg.model_id == "Qwen/Qwen3-1.7B" and cfg.max_length == 2048
    assert cfg.effective_batch_size == 16 and cfg.num_train_epochs == 3
    assert cfg.learning_rate == 2e-4 and cfg.optim == "paged_adamw_8bit"
    assert (cfg.lora.r, cfg.lora.lora_alpha, cfg.lora.lora_dropout) == (16, 32, 0.05)
    assert cfg.lora.target_modules == "all-linear" and cfg.gradient_checkpointing


def test_unknown_keys_and_bad_alignment_are_rejected() -> None:
    with pytest.raises(ValidationError):
        TrainConfig.model_validate({"learning_rat": 1})
    with pytest.raises(ValidationError):
        TrainConfig(eval_steps=25, save_steps=30)
    TrainConfig(eval_steps=25, save_steps=50)


def test_smoke_config_is_tiny_and_stored_outside_models() -> None:
    cfg = load_train_config(CONFIGS / "train_smoke.yaml")
    assert cfg.max_steps == 2 and cfg.max_train_rows is not None and cfg.max_train_rows <= 40
    assert str(cfg.output_root) == "artifacts/smoke"


def test_precision_resolution() -> None:
    assert resolve_precision("fp16") == {"precision": "fp16", "bf16": False, "fp16": True}
    auto = resolve_precision("auto")
    assert auto["bf16"] != auto["fp16"] or auto["precision"] == "fp32"
    with pytest.raises(ValueError):
        resolve_precision("int4")


def test_only_supported_renames_warmup_ratio_for_new_transformers() -> None:
    import dataclasses

    @dataclasses.dataclass
    class New:
        warmup_steps: float = 0

    @dataclasses.dataclass
    class Old:
        warmup_ratio: float = 0

    assert _only_supported(New, warmup_ratio=0.03, bogus=1) == {"warmup_steps": 0.03}
    assert _only_supported(Old, warmup_ratio=0.03, bogus=1) == {"warmup_ratio": 0.03}


def test_data_files_are_under_project(tmp_path: Path) -> None:
    assert (PROJECT_ROOT / "data" / "safety" / "safety_test.jsonl").exists()
