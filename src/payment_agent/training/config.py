"""Training configuration (YAML -> validated model)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from payment_agent.settings import PROJECT_ROOT

DEFAULT_TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LoraSettings(_Strict):
    r: int = Field(default=16, ge=1)
    lora_alpha: int = Field(default=32, ge=1)
    lora_dropout: float = Field(default=0.05, ge=0, lt=1)
    bias: Literal["none", "all", "lora_only"] = "none"
    task_type: Literal["CAUSAL_LM"] = "CAUSAL_LM"
    # "all-linear" (PEFT keyword) or an explicit list of projection names.
    target_modules: str | list[str] = "all-linear"


class TrainConfig(_Strict):
    run_label: str = "qwen3-1.7b"
    model_id: str = "Qwen/Qwen3-1.7B"
    model_revision: str | None = None

    train_file: Path = Path("data/generated/sft_train.jsonl")
    validation_file: Path = Path("data/generated/sft_validation.jsonl")
    output_root: Path = Path("artifacts/models")
    max_train_rows: int | None = Field(default=None, ge=1)
    max_eval_rows: int | None = Field(default=None, ge=1)

    max_length: int = Field(default=2048, ge=128)
    num_train_epochs: float = Field(default=3, gt=0)
    max_steps: int = -1
    learning_rate: float = Field(default=2e-4, gt=0)
    per_device_train_batch_size: int = Field(default=2, ge=1)
    per_device_eval_batch_size: int = Field(default=2, ge=1)
    gradient_accumulation_steps: int = Field(default=8, ge=1)
    warmup_ratio: float = Field(default=0.03, ge=0, lt=1)
    lr_scheduler_type: str = "cosine"
    weight_decay: float = Field(default=0.01, ge=0)
    max_grad_norm: float = Field(default=1.0, gt=0)
    logging_steps: int = Field(default=5, ge=1)
    evaluate_during_training: bool = True
    eval_steps: int = Field(default=25, ge=1)
    save_steps: int = Field(default=25, ge=1)
    save_total_limit: int = Field(default=2, ge=1)
    precision: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"
    seed: int = 42
    deterministic: bool = False
    report_to: str = "tensorboard"
    completion_only_loss: bool = True

    # auto: 4-bit NF4 when CUDA is present, otherwise unquantized (CPU/MPS local smoke tests).
    quantization: Literal["auto", "4bit", "none"] = "auto"
    lora: LoraSettings = LoraSettings()

    # After training: reload the saved adapter in-process and generate one action.
    post_train_check: bool = True

    @model_validator(mode="after")
    def _eval_save_alignment(self) -> TrainConfig:
        if self.evaluate_during_training and self.save_steps % self.eval_steps != 0:
            raise ValueError(
                "save_steps must be a multiple of eval_steps (best-checkpoint loading)"
            )
        return self

    @property
    def effective_batch_size(self) -> int:
        return self.per_device_train_batch_size * self.gradient_accumulation_steps


def load_train_config(path: Path) -> TrainConfig:
    data = yaml.safe_load(path.read_text()) or {}
    return TrainConfig.model_validate(data)


def resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path
