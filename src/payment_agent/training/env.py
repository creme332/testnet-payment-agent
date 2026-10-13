"""Runtime environment helpers: seeding, device probing, package versions.

``torch`` is imported lazily so the rest of the package works without the ``ml`` extra.
"""

from __future__ import annotations

import random
from importlib.metadata import PackageNotFoundError, version  # safety-allow: read-only metadata
from pathlib import Path
from typing import Any

from payment_agent.settings import PROJECT_ROOT

PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "bitsandbytes",
    "datasets",
    "safetensors",
    "tokenizers",
    "gradio",
    "web3",
    "pydantic",
)


def package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in PACKAGES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "not-installed"
    return out


def git_commit(root: Path | None = None) -> str | None:
    """Current commit hash read straight from ``.git`` (no child process)."""
    git_dir = (root or PROJECT_ROOT) / ".git"
    try:
        head = (git_dir / "HEAD").read_text().strip()
        if not head.startswith("ref: "):
            return head or None
        ref = head[5:]
        ref_file = git_dir / ref
        if ref_file.exists():
            return ref_file.read_text().strip() or None
        for line in (git_dir / "packed-refs").read_text().splitlines():
            if line.endswith(" " + ref):
                return line.split()[0]
    except OSError:
        return None
    return None


def resolved_revision(model_id: str, requested: str | None = None) -> str | None:
    """Commit hash of the locally cached snapshot (``requested`` wins when pinned)."""
    if requested:
        return requested
    try:
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(model_id, "config.json")
    except Exception:  # noqa: BLE001 - metadata only; never fail a run for it
        return None
    if isinstance(path, str) and "snapshots" in path:
        return Path(path).parent.name
    return None


def cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def bf16_supported() -> bool:
    if not cuda_available():
        return False
    import torch

    return bool(torch.cuda.is_bf16_supported())


def gpu_info() -> dict[str, Any]:
    """GPU name, CUDA version and memory; ``{"cuda": False}`` on CPU-only machines."""
    try:
        import torch
    except ImportError:
        return {"cuda": False, "torch": None}
    if not torch.cuda.is_available():
        mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        return {"cuda": False, "mps": mps, "torch": torch.__version__}
    props = torch.cuda.get_device_properties(0)
    return {
        "cuda": True,
        "gpu_name": props.name,
        "gpu_total_memory_gb": round(props.total_memory / 1024**3, 2),
        "cuda_version": torch.version.cuda,
        "bf16_supported": bool(torch.cuda.is_bf16_supported()),
        "torch": torch.__version__,
    }


def peak_gpu_memory_gb() -> float | None:
    if not cuda_available():
        return None
    import torch

    return round(float(torch.cuda.max_memory_allocated()) / 1024**3, 3)


def reset_peak_gpu_memory() -> None:
    if cuda_available():
        import torch

        torch.cuda.reset_peak_memory_stats()


def seed_everything(seed: int, deterministic: bool = False) -> dict[str, Any]:
    """Seed python, numpy and torch (CPU + all CUDA devices). Returns what was applied."""
    random.seed(seed)
    applied: dict[str, Any] = {"seed": seed, "python": True}
    try:
        import numpy as np

        np.random.seed(seed)
        applied["numpy"] = True
    except ImportError:
        applied["numpy"] = False
    try:
        import torch
    except ImportError:
        applied["torch"] = False
        return applied
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    applied["torch"] = True
    applied["deterministic_algorithms"] = deterministic
    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)
    return applied


def resolve_precision(requested: str) -> dict[str, Any]:
    """Resolve ``auto`` to bf16 / fp16 (CUDA) or fp32 (CPU / MPS)."""
    if requested not in {"auto", "bf16", "fp16", "fp32"}:
        raise ValueError(f"unknown precision {requested!r}")
    if requested == "auto":
        if bf16_supported():
            requested = "bf16"
        elif cuda_available():
            requested = "fp16"
        else:
            requested = "fp32"
    return {"precision": requested, "bf16": requested == "bf16", "fp16": requested == "fp16"}
