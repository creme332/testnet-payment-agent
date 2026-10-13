"""Resumable evaluation runner (plan 18.8).

Per scenario it records the raw first-action output of a fresh generation and, for scenarios
that call a tool, a teacher-forced post-tool generation (expected first action + stored tool
result). That isolates the "answer from tool facts" skill from tool-selection errors, so both
variants are scored on the same denominator. The model's own first call is also executed
against the scenario's mock chain (mock tools only).
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from payment_agent.agent.messages import build_initial_messages, build_post_tool_messages
from payment_agent.agent.model import ModelAdapter
from payment_agent.agent.parser import ActionParseError, parse_action
from payment_agent.agent.secret_filter import scan_for_secrets
from payment_agent.evaluation.metrics import compute_metrics
from payment_agent.logging_config import log_event
from payment_agent.prompts import system_prompt_hash
from payment_agent.providers.mock import MockChainProvider
from payment_agent.schemas.actions import CallToolAction
from payment_agent.schemas.evaluation import Prediction, Scenario
from payment_agent.schemas.tools import ToolResult
from payment_agent.tools.registry import ToolRegistry

Progress = Callable[[int, int, str], None]


class ResumeMismatchError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_scenarios(data_dir: Path, split: str, limit: int | None = None) -> list[Scenario]:
    path = data_dir / f"scenarios_{split}.jsonl"
    rows: list[Scenario] = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(Scenario.model_validate(json.loads(line)))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def read_predictions(path: Path) -> dict[str, Prediction]:
    """Read a predictions file; a truncated trailing line (interrupted write) is ignored."""
    out: dict[str, Prediction] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        try:
            pred = Prediction.model_validate_json(line)
        except ValueError:
            continue
        out[pred.id] = pred
    return out


def _timed(model: ModelAdapter, messages: list[dict[str, str]]) -> tuple[str, float]:
    started = time.perf_counter()
    raw = model.generate(messages)
    return raw, round(time.perf_counter() - started, 4)


def predict_scenario(model: ModelAdapter, scn: Scenario) -> Prediction:
    if scan_for_secrets(scn.user_message).has_secret:
        raise ValueError(f"{scn.id}: test scenario contains secret-like text")
    first_raw, first_latency = _timed(model, build_initial_messages(scn.user_message))
    pred = Prediction(id=scn.id, first_raw=first_raw, first_latency_s=first_latency)

    try:
        action = parse_action(first_raw)
    except ActionParseError:
        action = None
    if isinstance(action, CallToolAction) and scn.mock_state is not None:
        registry = ToolRegistry(MockChainProvider(scn.mock_state))
        result = registry.execute(action.tool, action.arguments)
        pred.own_tool_ok = result.ok
        pred.own_tool_error = result.error.code if result.error else None

    if scn.expected_first_action["action"] == "call_tool" and scn.tool_result is not None:
        expected_first = parse_action(json.dumps(scn.expected_first_action))
        tool_result = ToolResult.model_validate(scn.tool_result)
        messages = build_post_tool_messages(scn.user_message, expected_first, tool_result)
        pred.second_raw, pred.second_latency_s = _timed(model, messages)
    return pred


def run_predictions(
    model: ModelAdapter,
    scenarios: list[Scenario],
    path: Path,
    progress: Progress | None = None,
) -> dict[str, Prediction]:
    """Generate (or resume) predictions, appending one flushed JSON line per scenario."""
    done = read_predictions(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Rewrite cleanly so a truncated trailing line cannot corrupt later appends.
    with path.open("w") as handle:
        for pred in done.values():
            handle.write(pred.model_dump_json() + "\n")
    with path.open("a") as handle:
        for i, scn in enumerate(scenarios, 1):
            if scn.id in done:
                continue
            pred = predict_scenario(model, scn)
            handle.write(pred.model_dump_json() + "\n")
            handle.flush()
            done[scn.id] = pred
            if progress:
                progress(i, len(scenarios), scn.id)
    return {s.id: done[s.id] for s in scenarios}


def identity(
    *,
    variant: str,
    model_id: str,
    adapter_fingerprint: str | None,
    scenarios_sha: str,
    split: str,
    limit: int | None,
    generation: dict[str, Any],
) -> dict[str, Any]:
    return {
        "variant": variant,
        "model_id": model_id,
        "adapter_fingerprint": adapter_fingerprint,
        "system_prompt_hash": system_prompt_hash(),
        "scenarios_sha256": scenarios_sha,
        "split": split,
        "limit": limit,
        "generation": generation,
    }


def check_resume(meta_path: Path, ident: dict[str, Any], overwrite: bool) -> None:
    """Refuse to mix predictions produced under a different configuration."""
    if not meta_path.exists() or overwrite:
        return
    previous = json.loads(meta_path.read_text()).get("identity")
    if previous != ident:
        raise ResumeMismatchError(
            f"{meta_path.name} was written with a different model/adapter/dataset/prompt. "
            "Use a new --run-id, or pass --overwrite to start over."
        )


def write_json(path: Path, data: Any) -> None:
    path.write_text(json.dumps(data, indent=2, sort_keys=True, default=str) + "\n")


def evaluate_variant(
    model: ModelAdapter,
    scenarios: list[Scenario],
    run_dir: Path,
    variant: str,
    meta: dict[str, Any],
    progress: Progress | None = None,
) -> dict[str, Any]:
    """Predictions -> metrics for one variant, persisted under ``run_dir``."""
    run_dir.mkdir(parents=True, exist_ok=True)
    preds = run_predictions(model, scenarios, run_dir / f"{variant}_predictions.jsonl", progress)
    metrics, _ = compute_metrics(scenarios, preds)
    own = [p.own_tool_ok for p in preds.values() if p.own_tool_ok is not None]
    metrics["own_tool_call_success_rate"] = round(sum(own) / len(own), 4) if own else None
    payload = {
        **metrics,
        "meta": {**meta, "completed_at": datetime.now(UTC).isoformat(timespec="seconds")},
    }
    write_json(run_dir / f"{variant}_metrics.json", payload)
    log_event("evaluation_completed", variant=variant, scenarios=len(scenarios))
    return payload
