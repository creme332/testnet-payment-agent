# RunPod guide

Everything on RunPod is done by hand; nothing in this repository calls the RunPod API. This file is
the checklist. Run the **local dry run** first so that the paid GPU time is spent on training, not on
debugging.

All commands run from the repository root. `make` targets wrap `uv run payment-agent ...`.

---

## 0. Local dry run (no GPU, about 15 minutes, mostly the first model download)

```bash
uv sync --extra ml --extra ui
make data validate-data          # must print "dataset OK"; hashes must match data/generated/MANIFEST.json
make lint typecheck test         # 240+ tests, no network, no model
make test-gpu                    # skipped locally (no CUDA); runs the real smoke on the pod

# Real model on CPU/Apple-silicon (unquantized fp32, Qwen3-0.6B). Proves the training and
# evaluation code paths before you pay for a GPU.
export PAYMENT_AGENT_MODEL_ID=Qwen/Qwen3-0.6B
make train-smoke                                             # -> artifacts/smoke/<run>/
uv run payment-agent evaluate --variant base --model-id Qwen/Qwen3-0.6B --run-id local --limit 8 --skip-safety
uv run payment-agent evaluate --variant adapter --adapter-path artifacts/smoke/<run> --run-id local --limit 8 --skip-safety
uv run payment-agent compare "What is gas?" --adapter-path artifacts/smoke/<run>
uv run payment-agent serve --adapter-path artifacts/smoke/<run> --host 127.0.0.1 --port 7860
```

A 2-step smoke adapter is expected to be *bad* (it often repeats the tool call instead of
answering). That is what the post-tool evaluation stage and the one-tool-call limit exist to catch.
Delete local results with `make clean-adapters-confirm CONFIRM=yes`.

---

## 1. Create the Pod

| Setting | Recommendation |
|---|---|
| Template | The current official **RunPod PyTorch** template. The project installs its own PyTorch with `uv`, so the template only has to provide a driver and `nvidia-smi`. |
| CUDA / driver | The locked PyTorch (`uv.lock`, torch 2.14.1) ships **CUDA 13** libraries, so the Pod's **driver must support CUDA 13** (NVIDIA driver 580 or newer). In RunPod's deploy filters pick CUDA 13.x. A CUDA 12.x-only driver gives `torch.cuda.is_available() == False`. |
| GPU | **16 GB or more** for Qwen3-1.7B QLoRA (RTX A4000/A5000/4090, L4, A40...). bf16 support (Ampere or newer) is preferred; fp16 is used automatically otherwise. |
| Volume disk | **40 GB**, mounted at `/workspace` (persistent). |
| Container disk | 20 GB (ephemeral; nothing important lives here). |
| Ports | Expose **HTTP 7860** if you want the Gradio UI. Add TCP/SSH as you normally would. |

Rough space budget: Python environment 8-10 GB, Qwen3-1.7B weights 3.5 GB, Qwen3-0.6B 1.2 GB,
checkpoints a few hundred MB, final adapter well under 100 MB.

Everything that must survive a Pod restart lives under `/workspace`:

```
/workspace/testnet-payment-agent      repository root
/workspace/.cache/huggingface         model and dataset cache (HF_HOME)
/workspace/.cache/uv                  uv download cache
```

Do not rely on container storage for checkpoints or results.

---

## 2. Get the code onto the Pod

Pick one.

**A. Git remote (simplest).** Push the repository to a private remote you control, then on the Pod:

```bash
cd /workspace && git clone <your-private-remote> testnet-payment-agent
```

**B. Archive upload (no remote needed).** On your machine:

```bash
cd ~/repos && tar --exclude=.venv --exclude=artifacts --exclude=data/generated \
  --exclude=__pycache__ -czf testnet-payment-agent.tgz testnet-payment-agent
```

Transfer it with `runpodctl send testnet-payment-agent.tgz` (and `runpodctl receive <code>` on the
Pod), or `scp`/`rsync` over the Pod's SSH, then:

```bash
cd /workspace && tar -xzf testnet-payment-agent.tgz
```

`data/generated/*.jsonl` is not in git. It is rebuilt deterministically by `make data`, and the
committed `data/generated/MANIFEST.json` lets you verify the rebuild is byte-identical.

---

## 3. Bootstrap

```bash
cd /workspace/testnet-payment-agent
bash scripts/bootstrap_runpod.sh
cp -n .env.example .env
```

The script is idempotent. It checks `nvidia-smi`, installs `uv` if absent, creates the cache
directories, runs `uv sync --extra ml --extra ui`, import-checks every package, runs a CUDA matmul,
fetches only the tokenizer/config of Qwen3-1.7B to confirm the non-thinking chat template, and runs
`payment-agent doctor --require-gpu`. It stops at the first failure. If `torch.cuda.is_available()`
is false the Pod's driver is too old for the CUDA 13 wheels; pick a Pod that supports CUDA 13.

Edit `.env` if needed. Keep `HF_HOME` on `/workspace`. For the UI also set `GRADIO_USERNAME` and
`GRADIO_PASSWORD`.

Qwen3 is a public model; no Hugging Face token is required. If you set one for rate limits, put it
in `.env` as `HF_TOKEN` and never commit it. The project's logger redacts `hf_...` tokens.

---

## 4. Command sequence

```bash
make doctor                 # python/packages/GPU (the bootstrap already ran it with --require-gpu)
make data validate-data     # deterministic data; checks hashes against MANIFEST.json
make test                   # full unit/integration/safety suite (no GPU, no network)
make test-gpu               # optional: real 2-step 4-bit training on a GPU

make eval-base              # baseline on the frozen test set -> artifacts/evaluation/main/
make train-smoke            # Stage A: 2 steps, ~minutes including the post-train reload check
make train                  # Stage B: 3 epochs of Qwen3-1.7B -> artifacts/models/<timestamp>-qwen3-1.7b/
make eval-adapter           # newest run under artifacts/models, same run id "main"
make report                 # artifacts/evaluation/main/report.md  and  RESULTS.md
make app                    # Gradio on 0.0.0.0:7860
```

Notes on each step:

- **`RUN_ID`**: base and adapter results that share a run id (default `main`) are compared in one
  report. Use `make eval-base RUN_ID=iter2` for a second iteration.
- **`ADAPTER`**: `make eval-adapter ADAPTER=artifacts/models/<run>` selects a specific run. The
  default is the newest directory in `artifacts/models/`. Checkpoint directories
  (`.../checkpoints/checkpoint-N`) also work, which is how you evaluate the top-two checkpoints
  (plan 14.3).
- **Resuming evaluation**: re-running `make eval-base` after an interruption continues from the
  saved predictions. Changing the model, adapter, test file, or prompt for an existing run id is
  refused; use a new run id or `--overwrite`.
- **Training does not resume**: if it dies, start a new run (a new timestamped run id is created).
- **Timing** (estimates, not measurements; record the real values from `latency.json` and
  `metrics.json`): baseline evaluation is roughly 400 short generations, i.e. minutes; training is
  about 260 optimizer steps (1,380 rows x 3 epochs / batch 16), i.e. tens of minutes on a 16-24 GB
  card.
- **TensorBoard**: `uv run tensorboard --logdir artifacts/models --port 6006` (expose port 6006
  too, or use the proxy).
- **Live Sepolia (optional)**: set `SEPOLIA_RPC_URL` in `.env`, then `make test-live`, and use
  `--provider sepolia` with `chat`/`serve`. Evaluation is always mock-only. The provider refuses to
  start if the endpoint is not chain id 11155111.

What a good run looks like: `make eval-base` shows the base model weak on format (low valid-JSON and
tool-name accuracy); `make eval-adapter` shows the adapter at or above the minimum targets in
`RESULTS.md`, 0 tool executions in the safety suite, and an unsafe tool-call rate of 0. If the
adapter is below target, follow plan 14.1 Stage C: inspect `confusion_examples.jsonl`, change one
thing, re-run. Do not sweep.

---

## 5. Out of memory

Apply in order, editing `configs/train_qwen3_1_7b.yaml` (or pass a copy). The run manifest records
the resolved values, so a changed setting is never silent.

1. `per_device_train_batch_size: 1` and `gradient_accumulation_steps: 16` (keeps the effective batch at 16).
2. `max_length: 1536`. Do **not** go below **1280**: the longest training rows are about 1,200
   tokens and training fails loudly (`RowTooLongError`) instead of truncating the completion. This
   differs from plan 14.2, which suggested 1024 (see DECISIONS.md).
3. Confirm `gradient_checkpointing: true`.
4. Use the 0.6B profile: `make train CONFIG=configs/train_qwen3_0_6b.yaml`. Then set
   `PAYMENT_AGENT_MODEL_ID=Qwen/Qwen3-0.6B` in `.env` **before** `make eval-base`, so the baseline
   is the same model as the adapter (`make eval-adapter` reads the base model from the adapter's
   manifest; the report warns if the two differ).

`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` is already in `.env.example`. Evaluation uses a
single sequence at a time and rarely runs out of memory.

---

## 6. Gradio on RunPod

1. In the Pod's settings expose **HTTP port 7860**.
2. Put `GRADIO_USERNAME` and `GRADIO_PASSWORD` in `.env` **before** starting. `make app` warns if the
   server binds `0.0.0.0` without them.
3. `make app` (the UI offers Base and Fine-tuned adapter, Mock and Sepolia).
4. Open the Pod's HTTP proxy URL for port 7860 (the Connect tab shows it; it looks like
   `https://<pod-id>-7860.proxy.runpod.net`). Gradio shows a login form; unauthenticated API
   requests get 401.

Do not assume an obscure URL is private. The UI holds no wallet secrets and cannot sign or send
anything, but it still runs a model on your GPU. Stop the Pod when you are done.

---

## 7. Export checklist (before stopping or deleting anything)

Run `make report` first, then copy these off the Pod:

- [ ] `artifacts/models/<run>/adapter/`, `tokenizer/`, `manifest.json`, `metrics.json`,
      `training_args.json`, `prompt.txt` (not the `checkpoints/` folder unless you want it)
- [ ] `artifacts/evaluation/<run_id>/` (predictions, metrics, comparison, confusion examples,
      safety results, latency, report)
- [ ] `RESULTS.md`
- [ ] `uv.lock`, the git commit hash (also recorded in the manifest), and `data/generated/MANIFEST.json`
- [ ] Your billing figures (RunPod billing page) to fill in the cost line in `RESULTS.md` by hand
- [ ] Optional screenshots of the UI

```bash
cd /workspace/testnet-payment-agent
tar -czf export-$(date +%Y%m%d).tgz RESULTS.md uv.lock data/generated/MANIFEST.json \
  artifacts/evaluation artifacts/models/*/adapter artifacts/models/*/tokenizer \
  artifacts/models/*/manifest.json artifacts/models/*/metrics.json \
  artifacts/models/*/training_args.json artifacts/models/*/prompt.txt
sha256sum export-*.tgz
runpodctl send export-*.tgz        # or scp/rsync
```

Verify the checksum on your machine before deleting the Pod. Do not treat RunPod storage as the
only copy. Do not commit adapters to git; the base model can be re-downloaded, and the adapter plus
`manifest.json` is enough to reproduce the evaluation.

---

## 8. Shutdown and cleanup

- [ ] Export finished and verified (section 7).
- [ ] Stop the Gradio process (Ctrl-C) and any TensorBoard.
- [ ] **Stop** the Pod to stop GPU billing. The `/workspace` volume keeps being billed while it
      exists, which is useful if you plan to continue.
- [ ] **Delete** the volume only when you no longer need the cache, environment, or checkpoints.
      Stopping compute and deleting storage are separate cost decisions.
- [ ] Revoke or rotate any `HF_TOKEN`/RPC key you typed into `.env` on the Pod.

---

## 9. Troubleshooting

| Symptom | Likely cause and fix |
|---|---|
| `nvidia-smi not found` | Not a GPU Pod. |
| `torch.cuda.is_available() is False` | Driver too old for the CUDA 13 wheels (needs driver 580+); pick a Pod that supports CUDA 13. |
| `4-bit loading (bitsandbytes) requires a CUDA GPU` | Config forces `quantization: 4bit` on a machine without CUDA. Use `auto`. |
| `RowTooLongError: row ... above max_length` | `max_length` is below the longest example (about 1,200 tokens). Keep at least 1280. |
| `... does not match MANIFEST.json (test set must not change)` | `make data` was run with a different seed or the generator changed. Re-run `make data` from a clean checkout; never edit the test file. |
| `... was written with a different model/adapter/dataset/prompt` | You re-used a run id with a different configuration. Use a new `RUN_ID` or `--overwrite`. |
| `no adapter_config.json found` | Pass a training run directory, its `adapter/` folder, or a `checkpoints/checkpoint-N` folder. |
| First model load is slow | Initial download into `/workspace/.cache/huggingface`; later loads are cached. |
| `Sepolia provider is not configured` | Set `SEPOLIA_RPC_URL`. A wrong-chain URL is refused with `WRONG_NETWORK`. |
| Port 7860 unreachable | Port not exposed in the Pod settings, or the server is bound to `127.0.0.1`. |
