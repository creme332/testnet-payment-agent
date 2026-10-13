# Status

- [x] M1 Repository and deterministic domain layer
- [x] M2 Agent protocol and bounded loop
- [x] M3 Dataset pipeline (`make data validate-data` passes; identical hashes across runs)
- [ ] M4 Base-model inference (needs RunPod GPU)
- [ ] M5 QLoRA training
- [ ] M6 Adapter evaluation
- [ ] M7 UI, Sepolia provider, final docs

Checks run locally (CPU): `pytest` (185 passed), `ruff check`, `ruff format --check`, `mypy src`.
