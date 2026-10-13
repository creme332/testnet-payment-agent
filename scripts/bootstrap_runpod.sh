#!/usr/bin/env bash
# Idempotent RunPod bootstrap: GPU checks, uv, environment, import checks, CUDA op, tokenizer smoke.
# Run from anywhere:  bash scripts/bootstrap_runpod.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
step() { printf '\n==> %s\n' "$*"; }
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

WORKSPACE="${WORKSPACE:-/workspace}"
export HF_HOME="${HF_HOME:-$WORKSPACE/.cache/huggingface}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-$HF_HOME/datasets}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$WORKSPACE/.cache/uv}"
export TOKENIZERS_PARALLELISM=false

step "GPU"
command -v nvidia-smi >/dev/null 2>&1 || fail "nvidia-smi not found. This script must run on a GPU pod."
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | while read -r mib; do
  if [ "$mib" -lt 15000 ]; then
    echo "WARNING: <16 GB VRAM. Use configs/train_qwen3_0_6b.yaml (see RUNPOD.md)."
  fi
done

step "System Python (informational; uv manages the project interpreter)"
python3 --version || true

step "uv"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi
uv --version

step "Persistent directories"
mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$UV_CACHE_DIR" \
  artifacts/models artifacts/evaluation artifacts/smoke data/generated

step "Environment (uv sync --extra ml --extra ui)"
uv sync --extra ml --extra ui

step "Import checks"
uv run python - <<'PY'
import importlib
mods = ["torch", "transformers", "trl", "peft", "accelerate", "bitsandbytes",
        "datasets", "gradio", "web3", "pydantic", "payment_agent"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  ok  {m:<14}{getattr(mod, '__version__', '')}")
    except Exception as exc:  # noqa: BLE001
        bad.append(m); print(f"  FAIL {m}: {type(exc).__name__}: {exc}")
raise SystemExit(1 if bad else 0)
PY

step "CUDA tensor operation"
uv run python - <<'PY'
import torch
assert torch.cuda.is_available(), "torch.cuda.is_available() is False; check the pod's driver/CUDA"
x = torch.randn(1024, 1024, device="cuda")
y = (x @ x).sum().item()
print(f"  torch {torch.__version__}, CUDA {torch.version.cuda}, device {torch.cuda.get_device_name(0)}, matmul ok ({y:.2f})")
print(f"  bf16 supported: {torch.cuda.is_bf16_supported()}")
PY

step "Tokenizer / model metadata smoke check (no weights downloaded, no training)"
uv run python - <<'PY'
from transformers import AutoConfig, AutoTokenizer
from payment_agent.training.compile import assert_non_thinking
for model_id in ("Qwen/Qwen3-1.7B",):
    cfg = AutoConfig.from_pretrained(model_id)
    tok = AutoTokenizer.from_pretrained(model_id)
    assert_non_thinking(tok)
    print(f"  {model_id}: {cfg.num_hidden_layers} layers, vocab {cfg.vocab_size}, non-thinking template ok")
PY

step "Project diagnostics"
uv run payment-agent doctor --require-gpu

cat <<EOF

Bootstrap complete. Next:
  cp -n .env.example .env
  make data validate-data test
  make eval-base
  make train-smoke
  make train
  make eval-adapter
  make report
  make app          # set GRADIO_USERNAME / GRADIO_PASSWORD in .env first
EOF
