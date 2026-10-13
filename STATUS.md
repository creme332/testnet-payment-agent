# Status

- [x] M1 Repository and deterministic domain layer
- [x] M2 Agent protocol and bounded loop
- [x] M3 Dataset pipeline (`make data validate-data` passes; identical hashes across runs)
- [x] M4 Base-model inference and evaluation code (verified locally with Qwen3-0.6B on CPU/MPS)
- [x] M5 QLoRA training code (2-step smoke verified locally, unquantized; 4-bit path needs CUDA)
- [x] M6 Adapter evaluation, comparison and report code
- [x] M7 Gradio UI, Sepolia provider, README, RUNPOD, DECISIONS, bootstrap script
- [ ] **Pending on RunPod (manual):** `make eval-base`, `make train`, `make eval-adapter`,
      `make report`, `make test-gpu`; then replace the placeholder `RESULTS.md` with the generated one.
- [ ] Optional: `make test-live` against a real Sepolia RPC.

Checks run locally (CPU): `pytest` (242 passed; 6 gpu/live tests deselected), `ruff check`,
`ruff format --check`, `mypy src`. Real-model local checks: smoke training, base and adapter
evaluation (8 scenarios), chat, compare, and the Gradio server with login.

No result in this repository comes from the 1.7B model; do not quote numbers until
`make report` has been run on the Pod.
