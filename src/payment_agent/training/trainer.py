"""QLoRA supervised fine-tuning with TRL (prompt-completion rows, completion-only loss)."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from payment_agent.agent.messages import build_initial_messages
from payment_agent.agent.parser import ActionParseError, parse_action
from payment_agent.logging_config import log_event
from payment_agent.prompts import build_system_prompt, system_prompt_hash
from payment_agent.training.compile import length_stats, read_jsonl, tokenize_rows
from payment_agent.training.config import (
    DEFAULT_TARGET_MODULES,
    TrainConfig,
    resolve_path,
)
from payment_agent.training.env import (
    git_commit,
    gpu_info,
    package_versions,
    peak_gpu_memory_gb,
    reset_peak_gpu_memory,
    resolve_precision,
    resolved_revision,
    seed_everything,
)
from payment_agent.training.loader import (
    build_lora_config,
    load_base_model,
    load_tokenizer,
    prepare_for_qlora,
)

POST_TRAIN_PROMPT = "Check the status of transaction 0x" + "ab" * 32 + " on Sepolia."


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def new_run_id(label: str) -> str:
    return f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{label}"


def _only_supported(cls: type, **kwargs: Any) -> dict[str, Any]:
    """Drop/rename kwargs that this TRL/Transformers version does not know (plan 14.1 note)."""
    names = {f.name for f in dataclasses.fields(cls)}
    out = dict(kwargs)
    if "warmup_ratio" in out and "warmup_ratio" not in names:
        out["warmup_steps"] = out.pop("warmup_ratio")  # Transformers >= 5: float = ratio
    return {k: v for k, v in out.items() if k in names}


def _json_default(value: Any) -> Any:
    if isinstance(value, (set, frozenset)):
        return sorted(value)
    if isinstance(value, Path):
        return str(value)
    return str(value)


def _write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=_json_default) + "\n")


def _dir_size_mb(path: Path) -> float:
    return round(sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1024**2, 3)


def _attach_lora(model: Any, config: TrainConfig) -> tuple[Any, list[str] | str]:
    """``all-linear`` first; explicit Qwen projections if the PEFT version rejects it."""
    from peft import get_peft_model

    lora = build_lora_config(config.lora)
    try:
        return get_peft_model(model, lora), config.lora.target_modules
    except ValueError:
        if config.lora.target_modules != "all-linear":
            raise
        fallback = config.lora.model_copy(update={"target_modules": list(DEFAULT_TARGET_MODULES)})
        return get_peft_model(model, build_lora_config(fallback)), list(DEFAULT_TARGET_MODULES)


def run_training(
    config: TrainConfig, run_id: str | None = None, config_path: Path | None = None
) -> Path:
    """Train an adapter. Returns the run directory under ``artifacts/models``."""
    import torch
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer

    started = _now()
    run_id = run_id or new_run_id(config.run_label)
    run_dir = resolve_path(config.output_root) / run_id
    if (run_dir / "manifest.json").exists():
        raise FileExistsError(f"{run_dir} already contains a finished run; choose another --run-id")
    run_dir.mkdir(parents=True, exist_ok=True)

    seeding = seed_everything(config.seed, config.deterministic)
    precision = resolve_precision(config.precision)
    log_event("training_started", run_id=run_id, model=config.model_id)

    train_path, val_path = resolve_path(config.train_file), resolve_path(config.validation_file)
    tokenizer = load_tokenizer(config.model_id, config.model_revision)
    train_rows = tokenize_rows(
        tokenizer, read_jsonl(train_path, config.max_train_rows), config.max_length
    )
    eval_rows = tokenize_rows(
        tokenizer, read_jsonl(val_path, config.max_eval_rows), config.max_length
    )
    token_stats = {"train": length_stats(train_rows), "validation": length_stats(eval_rows)}
    train_ds = Dataset.from_list([{k: v for k, v in r.items() if k != "id"} for r in train_rows])
    eval_ds = Dataset.from_list([{k: v for k, v in r.items() if k != "id"} for r in eval_rows])

    reset_peak_gpu_memory()
    base, quantized = load_base_model(config.model_id, config.model_revision, config.quantization)
    base = prepare_for_qlora(base, quantized, config.gradient_checkpointing)
    model, target_modules = _attach_lora(base, config)
    trainable, total = model.get_nb_trainable_parameters()

    optim = config.optim
    optim_substituted = False
    if not quantized and optim.startswith("paged_"):
        optim, optim_substituted = "adamw_torch", True  # bitsandbytes optimizers need CUDA

    evaluating = config.evaluate_during_training and len(eval_rows) > 0
    args = SFTConfig(
        **_only_supported(
            SFTConfig,
            output_dir=str(run_dir / "checkpoints"),
            max_length=config.max_length,
            completion_only_loss=config.completion_only_loss,
            num_train_epochs=config.num_train_epochs,
            max_steps=config.max_steps,
            learning_rate=config.learning_rate,
            per_device_train_batch_size=config.per_device_train_batch_size,
            per_device_eval_batch_size=config.per_device_eval_batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            warmup_ratio=config.warmup_ratio,
            lr_scheduler_type=config.lr_scheduler_type,
            weight_decay=config.weight_decay,
            max_grad_norm=config.max_grad_norm,
            logging_steps=config.logging_steps,
            eval_strategy="steps" if evaluating else "no",
            eval_steps=config.eval_steps,
            save_strategy="steps" if evaluating else "no",
            save_steps=config.save_steps,
            save_total_limit=config.save_total_limit,
            load_best_model_at_end=evaluating,
            metric_for_best_model="eval_loss" if evaluating else None,
            greater_is_better=False if evaluating else None,
            bf16=precision["bf16"],
            fp16=precision["fp16"],
            gradient_checkpointing=config.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False},
            optim=optim,
            seed=config.seed,
            data_seed=config.seed,
            report_to=config.report_to,
            dataloader_pin_memory=torch.cuda.is_available(),
        )
    )

    class _Events(TrainerCallback):  # type: ignore[misc]
        def on_save(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            log_event("training_checkpoint", run_id=run_id, step=state.global_step)

    trainer = SFTTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=eval_ds if evaluating else None,
        processing_class=tokenizer,
        callbacks=[_Events()],
    )
    t0 = time.perf_counter()
    result = trainer.train()
    train_seconds = time.perf_counter() - t0
    final_eval = dict(trainer.evaluate()) if evaluating else {}
    best_checkpoint = trainer.state.best_model_checkpoint

    adapter_dir = run_dir / "adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(run_dir / "tokenizer"))
    peak_mem = peak_gpu_memory_gb()

    metrics = {
        "train_runtime_s": round(train_seconds, 2),
        "train_samples": len(train_rows),
        "train_samples_per_second": result.metrics.get("train_samples_per_second"),
        "train_loss": result.metrics.get("train_loss"),
        "global_step": trainer.state.global_step,
        "epochs_completed": trainer.state.epoch,
        "final_eval": final_eval,
        "best_checkpoint": best_checkpoint,
        "best_metric": trainer.state.best_metric,
        "peak_gpu_memory_gb": peak_mem,
        "adapter_size_mb": _dir_size_mb(adapter_dir),
        "token_lengths": token_stats,
        "log_history": trainer.state.log_history,
    }
    _write_json(run_dir / "metrics.json", metrics)
    _write_json(run_dir / "training_args.json", args.to_dict())
    (run_dir / "prompt.txt").write_text(build_system_prompt() + "\n")

    manifest: dict[str, Any] = {
        "run_id": run_id,
        "base_model_id": config.model_id,
        "base_model_revision": resolved_revision(config.model_id, config.model_revision),
        "tokenizer_revision": resolved_revision(config.model_id, config.model_revision),
        "package_versions": package_versions(),
        "training_dataset": {
            "path": str(train_path),
            "sha256": sha256_file(train_path),
            "rows": len(train_rows),
        },
        "validation_dataset": {
            "path": str(val_path),
            "sha256": sha256_file(val_path),
            "rows": len(eval_rows),
        },
        "system_prompt_hash": system_prompt_hash(),
        "lora_config": config.lora.model_dump(),
        "target_modules_resolved": target_modules,
        "training_config": config.model_dump(mode="json"),
        "config_file": None if config_path is None else str(config_path),
        "resolved": {
            **precision,
            "quantized_4bit": quantized,
            "optim": optim,
            "optim_substituted": optim_substituted,
            "trainable_params": trainable,
            "total_params": total,
        },
        "seed": config.seed,
        "seeding": seeding,
        "gpu": gpu_info(),
        "started_at": started,
        "completed_at": _now(),
        "git_commit": git_commit(),
        "adapter_dir": "adapter",
    }

    del trainer, model, base
    manifest["post_train_check"] = (
        _post_train_check(config, adapter_dir) if config.post_train_check else None
    )
    _write_json(run_dir / "manifest.json", manifest)
    log_event("training_completed", run_id=run_id, steps=metrics["global_step"])
    return run_dir


def _post_train_check(config: TrainConfig, adapter_dir: Path) -> dict[str, Any]:
    """Reload the saved adapter and generate once. Reports parse status; only crashes fail."""
    from payment_agent.agent.hf_model import HFChatModel

    model = HFChatModel.load(
        config.model_id,
        adapter_dir,
        revision=config.model_revision,
        quantization=config.quantization,
    )
    try:
        raw = model.generate(build_initial_messages(POST_TRAIN_PROMPT))
    finally:
        model.unload()
    try:
        action = parse_action(raw).action
        error = None
    except ActionParseError as exc:
        action, error = None, exc.code
    return {"prompt": POST_TRAIN_PROMPT, "raw": raw, "parsed_action": action, "parse_error": error}


__all__ = ["new_run_id", "run_training", "sha256_file"]
