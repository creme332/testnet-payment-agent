"""Model/tokenizer loading with optional 4-bit NF4 quantization and LoRA adapters.

All heavy imports are local so that CPU-only environments can import the package.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from payment_agent.training.compile import assert_non_thinking
from payment_agent.training.config import DEFAULT_TARGET_MODULES, LoraSettings
from payment_agent.training.env import bf16_supported, cuda_available


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    quantized: bool
    adapter_path: Path | None
    load_seconds: float


def resolve_quantization(requested: str) -> bool:
    """True when 4-bit loading should be used."""
    if requested == "4bit":
        if not cuda_available():
            raise RuntimeError(
                "4-bit loading (bitsandbytes) requires a CUDA GPU; use quantization: none"
            )
        return True
    if requested == "none":
        return False
    return cuda_available()


def compute_dtype() -> Any:
    import torch

    if bf16_supported():
        return torch.bfloat16
    return torch.float16 if cuda_available() else torch.float32


def load_tokenizer(model_id: str, revision: str | None = None) -> Any:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    assert_non_thinking(tokenizer)
    return tokenizer


def load_base_model(
    model_id: str, revision: str | None, quantization: str = "auto"
) -> tuple[Any, bool]:
    import torch
    from transformers import AutoModelForCausalLM, BitsAndBytesConfig

    quantized = resolve_quantization(quantization)
    dtype = compute_dtype()
    kwargs: dict[str, Any] = {"revision": revision, "dtype": dtype}
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype,
        )
        kwargs["device_map"] = {"": torch.cuda.current_device()}
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if not quantized:
        if cuda_available():
            model.to("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            model.to("mps")
    return model, quantized


def resolve_adapter_dir(path: Path) -> Path:
    """Accept either ``<run>/adapter`` or the run directory itself."""
    if (path / "adapter_config.json").exists():
        return path
    if (path / "adapter" / "adapter_config.json").exists():
        return path / "adapter"
    raise FileNotFoundError(f"no adapter_config.json found in {path} or {path / 'adapter'}")


def load_for_inference(
    model_id: str,
    adapter_path: Path | None = None,
    revision: str | None = None,
    quantization: str = "auto",
) -> LoadedModel:
    """Base model (+ optional adapter) in eval mode, same 4-bit path as training."""
    started = time.perf_counter()
    tokenizer_source = model_id
    adapter_dir: Path | None = None
    if adapter_path is not None:
        adapter_dir = resolve_adapter_dir(adapter_path)
        saved_tokenizer = adapter_dir.parent / "tokenizer"
        if saved_tokenizer.exists():
            tokenizer_source = str(saved_tokenizer)
    tokenizer = load_tokenizer(tokenizer_source, None if tokenizer_source != model_id else revision)
    model, quantized = load_base_model(model_id, revision, quantization)
    if adapter_dir is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
    model.eval()
    return LoadedModel(model, tokenizer, quantized, adapter_dir, time.perf_counter() - started)


def build_lora_config(settings: LoraSettings) -> Any:
    from peft import LoraConfig

    return LoraConfig(
        r=settings.r,
        lora_alpha=settings.lora_alpha,
        lora_dropout=settings.lora_dropout,
        bias=settings.bias,
        task_type=settings.task_type,
        target_modules=settings.target_modules,
    )


def prepare_for_qlora(model: Any, quantized: bool, gradient_checkpointing: bool) -> Any:
    """PEFT k-bit preparation for quantized models; plain checkpointing flags otherwise."""
    if quantized:
        from peft import prepare_model_for_kbit_training

        return prepare_model_for_kbit_training(
            model, use_gradient_checkpointing=gradient_checkpointing
        )
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    return model


def explicit_target_modules() -> list[str]:
    return list(DEFAULT_TARGET_MODULES)
