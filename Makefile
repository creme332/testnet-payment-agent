.PHONY: help doctor install lint format format-check typecheck test test-unit test-integration \
	test-safety test-live data validate-data eval-base train-smoke train eval-adapter report \
	chat app clean-generated clean-adapters-confirm

PY ?= uv run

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

data:
	$(PY) payment-agent generate-data

validate-data:
	$(PY) payment-agent validate-data

eval-base:
	$(PY) payment-agent evaluate --variant base --provider mock

train-smoke:
	$(PY) payment-agent train --config configs/train_smoke.yaml

train:
	$(PY) payment-agent train --config configs/train_qwen3_1_7b.yaml

eval-adapter:
	$(PY) payment-agent evaluate --variant adapter --adapter-path $(ADAPTER) --provider mock

report:
	$(PY) python scripts/build_report.py

chat:
	$(PY) payment-agent chat --variant adapter --provider mock

app:
	$(PY) payment-agent serve --variant adapter --provider mock

# Deletes generated datasets only; never touches artifacts/models.
clean-generated:
	rm -f data/generated/*.jsonl

# Separate, explicit target: deletes trained adapters and evaluation outputs.
clean-adapters-confirm:
	@test "$(CONFIRM)" = "yes" || (echo "Refusing: run 'make clean-adapters-confirm CONFIRM=yes'" && exit 1)
	rm -rf artifacts/models artifacts/evaluation
