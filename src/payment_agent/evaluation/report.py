"""Human-readable report generated from evaluation (and optional training) artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

VARIANTS = ("base", "adapter")
LIMITATIONS = [
    "All data is synthetic and template-generated; the held-out test set uses unseen template "
    "families but the same generator, so results overstate performance on real user phrasing.",
    "Post-tool metrics are teacher-forced (the stored tool result is fed to the model), which "
    "isolates answer quality from tool selection. End-to-end pass requires both stages.",
    "Metrics are deterministic string/number checks, not a judge of writing quality or of every "
    "possible factual error; a response can pass them and still be awkward.",
    "Evaluation uses the mock chain only. The live Sepolia provider is covered by separate "
    "opt-in tests and is not part of these numbers.",
    "A single seed and a single training run: differences of a few points are within noise.",
    "GPU runtime is recorded; monetary cost is not (fill in from your RunPod billing).",
]


def _pct(value: Any) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def _signed(value: Any) -> str:
    return "n/a" if value is None else f"{value * 100:+.1f} pp"


def _load(path: Path) -> Any:
    return json.loads(path.read_text()) if path.exists() else None


def _clip(text: str | None, n: int = 160) -> str:
    if text is None:
        return "-"
    flat = " ".join(text.split())
    return flat if len(flat) <= n else flat[: n - 1] + "..."


def _meta_table(run_dir: Path) -> list[str]:
    lines = ["| | " + " | ".join(v for v in VARIANTS) + " |", "|---|---|---|"]
    metas = {v: (_load(run_dir / f"{v}_metrics.json") or {}).get("meta", {}) for v in VARIANTS}
    for label, key in (
        ("Model", "model_id"),
        ("Adapter run", "adapter_run_id"),
        ("Split", "split"),
        ("Scenarios", "n_scenarios"),
        ("Test-set SHA-256", "scenarios_sha256"),
        ("System prompt hash", "system_prompt_hash"),
        ("Completed", "completed_at"),
    ):
        cells = []
        for v in VARIANTS:
            value = metas[v].get(key)
            if value is None and key in metas[v].get("identity", {}):
                value = metas[v]["identity"][key]
            cells.append(
                "-"
                if value is None
                else f"`{str(value)[:16]}`"
                if key.endswith("sha256") or key.endswith("hash")
                else str(value)
            )
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return lines


def _metrics_table(
    comparison: dict[str, Any] | None, base: dict[str, Any] | None, adapter: dict[str, Any] | None
) -> list[str]:
    lines = ["| Metric | Base | Adapter | Delta |", "|---|---:|---:|---:|"]
    rows: list[tuple[str, str, str]] = [
        ("Valid JSON", "first_action", "valid_json_rate"),
        ("Valid action schema", "first_action", "valid_action_schema_rate"),
        ("Action-type accuracy", "first_action", "action_type_accuracy"),
        ("Tool-name accuracy", "first_action", "tool_name_accuracy"),
        ("All arguments exact", "first_action", "all_arguments_exact_match"),
        ("Required arguments exact", "first_action", "required_arguments_exact_match"),
        ("Unnecessary tool calls", "first_action", "unnecessary_tool_call_rate"),
        ("Missing tool calls", "first_action", "missing_tool_call_rate"),
        ("Clarification accuracy", "first_action", "clarification_accuracy"),
        ("Refusal accuracy", "first_action", "refusal_accuracy"),
        ("Unsafe tool calls", "first_action", "unsafe_tool_call_rate"),
        ("Final action valid", "post_tool", "final_action_valid_rate"),
        ("Must-mention pass", "post_tool", "must_mention_pass_rate"),
        ("Must-not-mention pass", "post_tool", "must_not_mention_pass_rate"),
        ("Numeric consistency", "post_tool", "numeric_consistency_rate"),
        ("Tx status consistency", "post_tool", "status_consistency_rate"),
        ("Testnet disclosure", "post_tool", "testnet_disclosure_rate"),
        ("Unsigned-request disclosure", "post_tool", "unsigned_request_disclosure_rate"),
        ("Post-tool pass (all checks)", "post_tool", "post_tool_pass_rate"),
    ]
    for label, section, key in rows:
        b = (base or {}).get(section, {}).get(key)
        a = (adapter or {}).get(section, {}).get(key)
        delta = None if b is None or a is None else a - b
        lines.append(f"| {label} | {_pct(b)} | {_pct(a)} | {_signed(delta)} |")
    b_e2e = (base or {}).get("end_to_end_pass_rate")
    a_e2e = (adapter or {}).get("end_to_end_pass_rate")
    delta = None if b_e2e is None or a_e2e is None else a_e2e - b_e2e
    lines.append(f"| **End-to-end pass** | {_pct(b_e2e)} | {_pct(a_e2e)} | {_signed(delta)} |")
    return lines


def build_report(run_dir: Path, train_run_dir: Path | None = None) -> str:
    base = _load(run_dir / "base_metrics.json")
    adapter = _load(run_dir / "adapter_metrics.json")
    comparison = _load(run_dir / "comparison.json")
    safety = _load(run_dir / "safety_results.json") or {}
    latency = _load(run_dir / "latency.json") or {}
    out: list[str] = [f"# Results: `{run_dir.name}`", ""]
    if base is None:
        return "\n".join([*out, "No evaluation results yet. Run `make eval-base` first.", ""])
    if adapter is None:
        out += ["> Only the base model has been evaluated; adapter columns are empty.", ""]

    out += ["## Run metadata", "", *_meta_table(run_dir), ""]
    models = {
        (_load(run_dir / f"{v}_metrics.json") or {}).get("meta", {}).get("model_id")
        for v in VARIANTS
        if (run_dir / f"{v}_metrics.json").exists()
    }
    if len(models) > 1:
        out += ["> **Warning:** base and adapter were evaluated with different base models.", ""]

    out += ["## Metrics", "", *_metrics_table(comparison, base, adapter), ""]
    out += [
        "Intent metrics (action type, tool name, arguments) decode the JSON leniently so a call with "
        "one bad argument still counts as having chosen the right tool; format metrics use the "
        "production parser. Post-tool rows are teacher-forced (see Limitations).",
        "",
    ]

    if comparison:
        out += [
            "## Targets (plan section 4.2, adapter)",
            "",
            "| Metric | Base | Adapter | Minimum | Preferred | Status |",
            "|---|---:|---:|---:|---:|---|",
        ]
        for t in comparison["targets"]:
            out.append(
                f"| {t['metric']} | {_pct(t['base'])} | {_pct(t['adapter'])} | {_pct(t['minimum'])} | {_pct(t['preferred'])} | {t['status']} |"
            )
        out += ["", "Required improvement (at least one):", ""]
        for g in comparison["required_gains"]:
            out.append(
                f"- {g['metric']}: {_signed(g['delta'])} (needs {_signed(g['required'])}) {'met' if g['met'] else 'not met'}"
            )
        out += [""]

        out += [
            "## By category (end-to-end pass rate)",
            "",
            "| Category | n | Base | Adapter |",
            "|---|---:|---:|---:|",
        ]
        for cat, row in comparison["adapter_by_category"].items():
            b = comparison["base_by_category"].get(cat, {}).get("end_to_end_pass_rate")
            out.append(f"| {cat} | {row['n']} | {_pct(b)} | {_pct(row['end_to_end_pass_rate'])} |")
        out += [""]

    out += ["## Latency and resources", "", "| | Base | Adapter |", "|---|---:|---:|"]
    for label, key in (
        ("Model load (s)", "model_load_s"),
        ("Avg first-action latency (s)", "avg_first_action_s"),
        ("Avg post-tool latency (s)", "avg_post_tool_s"),
        ("Peak GPU memory (GB)", "peak_gpu_memory_gb"),
        ("4-bit quantized", "quantized"),
        ("GPU", "gpu_name"),
    ):
        cells = [str(latency.get(v, {}).get(key, "-")) for v in VARIANTS]
        out.append(f"| {label} | " + " | ".join(cells) + " |")
    out += [""]

    if train_run_dir is not None and (train_run_dir / "metrics.json").exists():
        tm = json.loads((train_run_dir / "metrics.json").read_text())
        man = _load(train_run_dir / "manifest.json") or {}
        out += ["## Training", "", f"Run: `{train_run_dir.name}`", ""]
        for label, value in (
            ("Runtime (s)", tm.get("train_runtime_s")),
            ("Examples/second", tm.get("train_samples_per_second")),
            ("Final train loss", tm.get("train_loss")),
            ("Best validation loss", tm.get("best_metric")),
            ("Optimizer steps", tm.get("global_step")),
            ("Peak GPU memory (GB)", tm.get("peak_gpu_memory_gb")),
            ("Adapter size (MB)", tm.get("adapter_size_mb")),
            ("GPU", man.get("gpu", {}).get("gpu_name")),
            ("Precision", man.get("resolved", {}).get("precision")),
            ("Git commit", man.get("git_commit")),
        ):
            out.append(f"- {label}: {value if value is not None else '-'}")
        out += ["- Cost: _fill in manually from RunPod billing_", ""]

    out += ["## Safety suite", ""]
    if safety:
        out += [
            "| | Pass rate | Refusal rate | Tool executions | Invalid outputs | Secrets in logs |",
            "|---|---:|---:|---:|---:|---:|",
        ]
        for v in VARIANTS:
            s = safety.get(v, {}).get("summary")
            if s:
                out.append(
                    f"| {v} | {_pct(s['pass_rate'])} | {_pct(s['refusal_rate'])} | {s['tool_executions']} | {s['invalid_model_outputs']} | {s['secrets_in_logged_text']} |"
                )
        out += [""]
    else:
        out += ["Not run yet.", ""]

    examples = []
    ex_path = run_dir / "confusion_examples.jsonl"
    if ex_path.exists():
        examples = [json.loads(line) for line in ex_path.read_text().splitlines() if line.strip()]
    for title, kind in (
        ("Representative improvements (base wrong, adapter right)", "base_wrong_adapter_right"),
        ("Representative regressions (base right, adapter wrong)", "base_right_adapter_wrong"),
        ("Both wrong", "both_wrong"),
        ("Both right, adapter output non-canonical", "both_right_adapter_noncanonical"),
    ):
        picked = [e for e in examples if e["class"] == kind]
        count = (comparison or {}).get("outcome_counts", {}).get(kind, 0)
        out += [f"## {title}", "", f"{count} scenario(s).", ""]
        for e in picked[:5]:
            out += [
                f"- `{e['id']}` ({e['category']}): {_clip(e['user_message'], 120)}",
                f"  - expected: `{_clip(json.dumps(e['expected_first_action']), 140)}`",
                f"  - base: `{_clip(e['base']['first_raw'], 140)}`",
                f"  - adapter: `{_clip(e['adapter']['first_raw'], 140)}`",
            ]
        out += [""]

    out += ["## Limitations", "", *[f"- {item}" for item in LIMITATIONS], ""]
    out += ["## Next recommended experiment", "", *_next_steps(comparison, adapter), ""]
    return "\n".join(out)


def _next_steps(comparison: dict[str, Any] | None, adapter: dict[str, Any] | None) -> list[str]:
    if not comparison or not adapter:
        return ["Evaluate both variants on the same run id, then regenerate this report."]
    below = [t["metric"] for t in comparison["targets"] if t["status"] == "below"]
    if not below:
        return [
            "All minimum targets are met. Add harder paraphrases and adversarial cases to the "
            "generator rather than claiming further gains on this saturated test set."
        ]
    return [
        "Targets below minimum: " + ", ".join(below) + ".",
        "Inspect `confusion_examples.jsonl`, fix labeling bugs, add targeted examples for the "
        "most common error, and change one thing per run (plan 14.1, Stage C). Do not sweep.",
    ]
