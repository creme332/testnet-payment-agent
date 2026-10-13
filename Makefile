.PHONY: help doctor install lint format format-check typecheck test test-unit test-integration \
	test-safety test-live test-gpu data validate-data eval-base train-smoke train eval-adapter report \
	chat app clean-generated clean-adapters-confirm

PY ?= uv run
# Training config for `make train`.
CONFIG ?= configs/train_qwen3_1_7b.yaml
# Evaluation run id: base and adapter results that share it are compared in one report.
RUN_ID ?= main
# Adapter to evaluate/serve: defaults to the newest training run under artifacts/models.
ADAPTER ?= $(shell ls -dt artifacts/models/*/ 2>/dev/null | head -1)

help:
	@grep -E '^[a-z-]+:' Makefile | cut -d: -f1 | sort

doctor:
	$(PY) payment-agent doctor

install:
	uv sync --extra ml --extra ui

lint:
	$(PY) ruff check .

format:
	$(PY) ruff format .

format-check:
	$(PY) ruff format --check .

typecheck:
	$(PY) mypy src

test:
	$(PY) pytest

test-unit:
	$(PY) pytest tests/unit

test-integration:
	$(PY) pytest tests/integration

test-safety:
	$(PY) pytest tests/safety

test-live:
	$(PY) pytest -m live tests/live

# Needs a CUDA GPU and downloads Qwen3-0.6B.
test-gpu:
	$(PY) pytest -m gpu tests/gpu

data:
	$(PY) payment-agent generate-data

validate-data:
	$(PY) payment-agent validate-data

eval-base:
	$(PY) payment-agent evaluate --variant base --provider mock --run-id $(RUN_ID)

train-smoke:
	$(PY) payment-agent train --config configs/train_smoke.yaml

train:
	$(PY) payment-agent train --config $(CONFIG)

eval-adapter:
	@test -n "$(ADAPTER)" || (echo "No adapter found. Run 'make train' or pass ADAPTER=artifacts/models/<run>" && exit 1)
	$(PY) payment-agent evaluate --variant adapter --adapter-path $(ADAPTER) --provider mock --run-id $(RUN_ID)

report:
	$(PY) python scripts/build_report.py --run-id $(RUN_ID) $(if $(ADAPTER),--train-run $(ADAPTER))

chat:
	$(PY) payment-agent chat --variant adapter --provider mock --adapter-path $(ADAPTER)

app:
	$(PY) payment-agent serve --variant adapter --provider mock --adapter-path $(ADAPTER)

# Deletes generated datasets only; never touches artifacts/models.
clean-generated:
	rm -f data/generated/*.jsonl

# Separate, explicit target: deletes trained adapters, smoke runs and evaluation outputs.
clean-adapters-confirm:
	@test "$(CONFIRM)" = "yes" || (echo "Refusing: run 'make clean-adapters-confirm CONFIRM=yes'" && exit 1)
	rm -rf artifacts/models artifacts/smoke artifacts/evaluation
