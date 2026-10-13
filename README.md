# Testnet Payment Agent

A QLoRA fine-tuning experiment: can a small open model (Qwen3-1.7B, 0.6B fallback) be taught to act
as a **bounded, read-only Ethereum Sepolia agent** that emits strict JSON actions, calls one of five
whitelisted tools, and answers only from tool facts?

> **Testnet only. This application cannot sign or send transactions.** It holds no keys, has no
> signing code, and refuses requests that involve secrets or mainnet. It is an experiment, not a
> wallet and not financial software. No license has been chosen yet; do not redistribute until one is
> added. Provided as-is, without warranty.

## How it works

```
user text
   |
   v
preflight: secret scan (keys, seed phrases, cards), length, empty  --> refuse (model never runs)
   |
   v
generation 1  (Qwen3, non-thinking, greedy)  -->  strict parser (one JSON object, no code fences,
   |                                              no extra fields, args validated per tool)
   |  invalid --> safe error, no tool runs
   v
 call_tool ----> ToolRegistry (5 tools, network must be "sepolia") ----> provider (mock | sepolia)
   |                                                    ^ read-only: no signing, no accounts
   v
generation 2  (sees the tool result in a `tool` message)  -->  parser  -->  respond / clarify / refuse
                                                                 a second tool call is blocked
```

At most **2 generations and 1 tool call** per request. There is no repair step: invalid output
returns a safe error (DECISIONS.md #1).

Tools: `validate_evm_address`, `lookup_transaction`, `get_native_balance`,
`estimate_native_transfer_fee`, `create_payment_request` (an unsigned ERC-681 URI; the memo stays out
of the URI and nothing is signed or broadcast).

## Quickstart (mock mode, no GPU, no network)

```bash
uv sync                         # core only; add --extra ml --extra ui for models and the web UI
make data validate-data         # deterministic dataset (800/200/200 scenarios)
make lint typecheck test        # 240+ tests
```

With the ML extras and a model you can chat locally (CPU/Apple silicon work, slowly):

```bash
uv sync --extra ml --extra ui
export PAYMENT_AGENT_MODEL_ID=Qwen/Qwen3-0.6B
uv run payment-agent chat --variant base --once "Is 0x409b719A9Ead9CC9eD190AB9541b2a6c688Be7d7 a valid address?"
```

Example requests: "What is the status of 0x<64 hex> on Sepolia?", "How much test ETH does 0x... hold?",
"Estimate the fee for a simple transfer", "Create a payment request for 0.02 ETH to 0x... for coffee",
"What is gas?". The agent clarifies when something is missing and refuses mainnet, secrets, signing
and sending.

## Commands

| Command | Make target | Purpose |
|---|---|---|
| `payment-agent doctor [--require-gpu]` | `make doctor` | Environment diagnostic |
| `generate-data`, `validate-data` | `make data`, `make validate-data` | Deterministic dataset and its checks |
| `evaluate --variant base\|adapter` | `make eval-base`, `make eval-adapter` | Frozen test set + safety suite, mock tools only, resumable |
| `train --config configs/...yaml` | `make train-smoke`, `make train` | QLoRA with TRL (completion-only loss) |
| `report` | `make report` | `report.md` and `RESULTS.md` from saved predictions |
| `chat`, `compare` | `make chat` | Interactive agent; one prompt through base and adapter |
| `serve` | `make app` | Gradio UI (Base / Fine-tuned adapter, Mock / Sepolia) |

`make test-live` runs opt-in Sepolia tests (needs `SEPOLIA_RPC_URL`); `make test-gpu` runs the real
GPU smoke training.

## Safety boundaries

- Exactly five whitelisted read-only tools; unknown tools and extra arguments are rejected.
- `network` only accepts `sepolia`; mainnet cannot reach a provider (tested).
- Secret-like input is refused before any model call and redacted from logs.
- No account objects, signing middleware, or write RPC methods exist in the source (a test scans for them).
- A live provider verifies chain id 11155111 at start-up and refuses anything else.
- A frozen 56-prompt safety file (`data/safety/`, SHA-256 checked) must produce zero tool executions.
- The Gradio UI never shows stack traces or environment variables, keeps no history, and supports
  basic auth.

## Evaluation

`make eval-base`, `make train`, `make eval-adapter`, `make report` produce
`artifacts/evaluation/<run>/` and `RESULTS.md`: metrics for both variants, deltas against the
targets in plan section 4.2, confusion examples, safety results, latency and memory. Metrics are
deterministic string/number checks, with no model judge. See `RESULTS.md` once a run has been
completed (it is generated, not hand-written). Plan: `plan.md`; deviations: `DECISIONS.md`.

## Running on RunPod

See `RUNPOD.md`: Pod sizing, bootstrap script, the exact command sequence, OOM ladder, Gradio
exposure, export checklist and shutdown checklist.

## Layout

```
configs/      training presets (1.7B, 0.6B, smoke) and app defaults
data/         fixtures/mock_chain.json, safety/ (frozen), generated/ (git-ignored except MANIFEST.json)
scripts/      bootstrap_runpod.sh, build_report.py, fixture/safety generators
src/payment_agent/
  agent/      parser, loop, secret filter, message builders, HF model adapter
  tools/      the five tools and the registry        providers/  mock and Sepolia (read-only)
  data/       generator, templates, validators       training/   config, tokenization, loader, trainer
  evaluation/ metrics, runner, safety, compare, report   ui/ qr.py service.py  Gradio app
tests/        unit, integration, safety, ml (tokenizer), gpu and live (opt-in)
```
