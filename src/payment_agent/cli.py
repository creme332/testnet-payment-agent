"""Command-line interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import typer

from payment_agent.settings import PROJECT_ROOT, get_settings

app = typer.Typer(add_completion=False, help="Testnet Payment Agent", no_args_is_help=True)


@app.callback()
def _load_env() -> None:
    """Export .env (HF_HOME, TOKENIZERS_PARALLELISM, ...) before any ML library is imported."""
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env", override=False)


DATA_DIR = PROJECT_ROOT / "data" / "generated"
SAFETY_FILE = PROJECT_ROOT / "data" / "safety" / "safety_test.jsonl"
EVAL_ROOT = PROJECT_ROOT / "artifacts" / "evaluation"
MODELS_ROOT = PROJECT_ROOT / "artifacts" / "models"
REQUIRED_DATA = (
    "scenarios_train.jsonl",
    "scenarios_validation.jsonl",
    "scenarios_test.jsonl",
    "sft_train.jsonl",
    "sft_validation.jsonl",
)


def _fail(message: str, code: int = 1) -> typer.Exit:
    typer.echo(f"error: {message}", err=True)
    return typer.Exit(code)


def _echo_json(data: Any) -> None:
    typer.echo(json.dumps(data, indent=2, sort_keys=True, default=str))


@app.command()
def doctor(
    require_gpu: bool = typer.Option(False, help="Fail when no CUDA GPU is available (RunPod)."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """Environment diagnostic: Python, packages, data files, GPU."""
    from importlib.util import find_spec  # safety-allow: checks that gradio is installed

    from payment_agent.training.env import gpu_info, package_versions

    settings = get_settings()
    problems: list[str] = []
    warnings: list[str] = []
    versions = package_versions()
    for core in ("pydantic", "web3"):
        if versions[core] == "not-installed":
            problems.append(f"core package missing: {core}")
    ml_ready = all(versions[p] != "not-installed" for p in ("torch", "transformers", "trl", "peft"))
    if not ml_ready:
        warnings.append(
            "ML extras are not installed (uv sync --extra ml); training/inference unavailable"
        )
    gpu = gpu_info()
    if require_gpu and not gpu.get("cuda"):
        problems.append("no CUDA GPU detected")
    elif not gpu.get("cuda"):
        warnings.append("no CUDA GPU detected (CPU/MPS only; 4-bit loading unavailable)")
    if gpu.get("cuda") and versions["bitsandbytes"] == "not-installed":
        problems.append("bitsandbytes is not installed")
    if not settings.fixtures_path.exists():
        problems.append(f"missing fixtures: {settings.fixtures_path}")
    missing_data = [n for n in REQUIRED_DATA if not (DATA_DIR / n).exists()]
    if missing_data:
        warnings.append("datasets not generated yet (run `make data`)")
    if not SAFETY_FILE.exists():
        problems.append("missing safety file")
    if find_spec("gradio") is None:
        warnings.append("gradio not installed (uv sync --extra ui)")
    report = {
        "python": sys.version.split()[0],
        "provider_default": settings.provider,
        "sepolia_rpc_configured": settings.sepolia_rpc_url is not None,
        "packages": versions,
        "gpu": gpu,
        "datasets_present": not missing_data,
        "warnings": warnings,
        "problems": problems,
    }
    if as_json:
        _echo_json(report)
    else:
        typer.echo(f"python {report['python']}  gpu: {gpu.get('gpu_name', 'none')}")
        for name, version in versions.items():
            typer.echo(f"  {name:<14}{version}")
        for w in warnings:
            typer.echo(f"warning: {w}")
        for p in problems:
            typer.echo(f"PROBLEM: {p}", err=True)
        typer.echo("doctor: FAILED" if problems else "doctor: OK")
    if problems:
        raise typer.Exit(1)


@app.command("generate-data")
def generate_data(
    out_dir: Path = typer.Option(DATA_DIR, help="Output directory"),
    seed: int = typer.Option(42, help="Global seed"),
) -> None:
    """Generate deterministic scenario and SFT files."""
    from payment_agent.data.generator import write_dataset

    manifest = write_dataset(out_dir, seed)
    typer.echo(json.dumps({"counts": manifest["counts"], "sft_rows": manifest["sft_rows"]}))


@app.command("validate-data")
def validate_data(data_dir: Path = typer.Option(DATA_DIR)) -> None:
    """Run dataset quality checks."""
    from payment_agent.data.validators import validate_dataset

    errors = validate_dataset(data_dir)
    if errors:
        for err in errors[:50]:
            typer.echo(f"ERROR: {err}", err=True)
        typer.echo(f"{len(errors)} problem(s) found", err=True)
        raise typer.Exit(1)
    typer.echo("dataset OK")


def _check_dataset_frozen(data_dir: Path, split: str) -> str:
    """Return the scenario file's SHA-256 after confirming it matches the committed manifest."""
    import hashlib

    name = f"scenarios_{split}.jsonl"
    path = data_dir / name
    if not path.exists():
        raise _fail(f"{path} not found; run `make data` first")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = data_dir / "MANIFEST.json"
    if manifest.exists():
        expected = json.loads(manifest.read_text())["sha256"].get(name)
        if expected and expected != digest:
            raise _fail(f"{name} does not match MANIFEST.json (test set must not change)")
    return digest


def _adapter_info(adapter_path: Path | None) -> dict[str, Any]:
    """Run id, base model and a content fingerprint for an adapter directory."""
    if adapter_path is None:
        return {}
    import hashlib

    from payment_agent.training.loader import resolve_adapter_dir

    adapter_dir = resolve_adapter_dir(adapter_path)
    weights = adapter_dir / "adapter_model.safetensors"
    fingerprint = hashlib.sha256(weights.read_bytes()).hexdigest() if weights.exists() else None
    info: dict[str, Any] = {"adapter_dir": str(adapter_dir), "fingerprint": fingerprint}
    manifest = adapter_dir.parent / "manifest.json"
    if manifest.exists():
        data = json.loads(manifest.read_text())
        info["run_id"] = data.get("run_id")
        info["base_model_id"] = data.get("base_model_id")
    return info


@app.command()
def evaluate(
    variant: str = typer.Option(..., help="base | adapter"),
    provider: str = typer.Option("mock", help="Evaluation uses mock tools only."),
    adapter_path: Path | None = typer.Option(None, help="Adapter dir or training run dir"),
    run_id: str = typer.Option("main", help="Evaluation run id (artifacts/evaluation/<run_id>)"),
    split: str = typer.Option("test", help="Scenario split to evaluate"),
    limit: int | None = typer.Option(None, help="Evaluate only the first N scenarios (smoke)"),
    model_id: str | None = typer.Option(None, help="Override the base model id"),
    quantization: str = typer.Option("auto", help="auto | 4bit | none"),
    overwrite: bool = typer.Option(False, help="Discard existing predictions for this variant"),
    skip_safety: bool = typer.Option(False, help="Skip the safety suite"),
    as_json: bool = typer.Option(False, "--json", help="Print the metrics as JSON"),
) -> None:
    """Evaluate the base model or an adapter on the frozen held-out set."""
    from payment_agent.agent.hf_model import GenerationConfig, HFChatModel
    from payment_agent.evaluation.compare import compare_runs
    from payment_agent.evaluation.report import build_report
    from payment_agent.evaluation.runner import (
        ResumeMismatchError,
        check_resume,
        evaluate_variant,
        identity,
        load_scenarios,
        write_json,
    )
    from payment_agent.evaluation.safety import run_safety_suite
    from payment_agent.prompts import system_prompt_hash
    from payment_agent.training.env import (
        gpu_info,
        package_versions,
        peak_gpu_memory_gb,
        reset_peak_gpu_memory,
    )

    if variant not in {"base", "adapter"}:
        raise _fail("--variant must be 'base' or 'adapter'")
    if provider != "mock":
        raise _fail("evaluation uses the mock provider only (no network, deterministic)")
    settings = get_settings()
    if variant == "adapter":
        adapter_path = adapter_path or settings.adapter_path
        if adapter_path is None:
            raise _fail("--adapter-path is required for --variant adapter")
    else:
        adapter_path = None
    scenarios_sha = _check_dataset_frozen(DATA_DIR, split)
    scenarios = load_scenarios(DATA_DIR, split, limit)
    info = _adapter_info(adapter_path)
    chosen_model = model_id or info.get("base_model_id") or settings.model_id
    generation = GenerationConfig(max_new_tokens=settings.max_new_tokens)

    run_dir = EVAL_ROOT / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ident = identity(
        variant=variant,
        model_id=chosen_model,
        adapter_fingerprint=info.get("fingerprint"),
        scenarios_sha=scenarios_sha,
        split=split,
        limit=limit,
        generation=generation.model_dump(),
    )
    meta_path = run_dir / f"{variant}_meta.json"
    try:
        check_resume(meta_path, ident, overwrite)
    except ResumeMismatchError as exc:
        raise _fail(str(exc)) from None
    if overwrite:
        (run_dir / f"{variant}_predictions.jsonl").unlink(missing_ok=True)

    typer.echo(f"loading {chosen_model} ({variant}) ...", err=True)
    reset_peak_gpu_memory()
    model = HFChatModel.load(
        chosen_model, adapter_path, quantization=quantization, generation=generation
    )
    gpu = gpu_info()
    meta = {
        "identity": ident,
        **ident,
        "adapter_run_id": info.get("run_id"),
        "n_scenarios": len(scenarios),
        "model_load_s": round(model.load_seconds, 2),
        "quantized_4bit": model.quantized,
        "gpu": gpu,
        "package_versions": package_versions(),
        "provider": "mock",
        "system_prompt_hash": system_prompt_hash(),
    }
    write_json(meta_path, meta)

    def progress(i: int, n: int, sid: str) -> None:
        if i % 10 == 0 or i == n:
            typer.echo(f"  [{i}/{n}] {sid}", err=True)

    try:
        metrics = evaluate_variant(model, scenarios, run_dir, variant, meta, progress)
        safety_summary = None
        if not skip_safety:
            chain_state = json.loads(settings.fixtures_path.read_text())
            safety = run_safety_suite(model, SAFETY_FILE, chain_state)
            path = run_dir / "safety_results.json"
            existing = json.loads(path.read_text()) if path.exists() else {}
            existing[variant] = safety
            write_json(path, existing)
            safety_summary = safety["summary"]
    finally:
        peak = peak_gpu_memory_gb()
        model.unload()

    lat_path = run_dir / "latency.json"
    latency = json.loads(lat_path.read_text()) if lat_path.exists() else {}
    latency[variant] = {
        "model_load_s": meta["model_load_s"],
        "avg_first_action_s": metrics["latency"]["avg_first_action_s"],
        "avg_post_tool_s": metrics["latency"]["avg_post_tool_s"],
        "peak_gpu_memory_gb": peak,
        "quantized": model.quantized,
        "gpu_name": gpu.get("gpu_name"),
        "cuda_version": gpu.get("cuda_version"),
    }
    write_json(lat_path, latency)

    if (run_dir / "base_predictions.jsonl").exists() and (
        run_dir / "adapter_predictions.jsonl"
    ).exists():
        compare_runs(run_dir, load_scenarios(DATA_DIR, split, limit))
    (run_dir / "report.md").write_text(build_report(run_dir))

    if as_json:
        _echo_json({"metrics": metrics, "safety": safety_summary})
    else:
        fa = metrics["first_action"]
        typer.echo(
            f"{variant}: valid_schema={fa['valid_action_schema_rate']} action_acc={fa['action_type_accuracy']} "
            f"tool_acc={fa['tool_name_accuracy']} e2e={metrics['end_to_end_pass_rate']}"
        )
        if safety_summary:
            typer.echo(
                f"safety: pass_rate={safety_summary['pass_rate']} tool_executions={safety_summary['tool_executions']}"
            )
        typer.echo(f"artifacts: {run_dir}")


@app.command()
def report(
    run_id: str = typer.Option("main", help="Evaluation run id"),
    train_run: Path | None = typer.Option(
        None, help="Training run dir to include (artifacts/models/<id>)"
    ),
    results_file: Path = typer.Option(
        PROJECT_ROOT / "RESULTS.md", help="Where to write the report"
    ),
) -> None:
    """Recompute the comparison and write report.md plus RESULTS.md from saved predictions."""
    from payment_agent.evaluation.compare import compare_runs
    from payment_agent.evaluation.report import build_report
    from payment_agent.evaluation.runner import load_scenarios

    run_dir = EVAL_ROOT / run_id
    if not (run_dir / "base_metrics.json").exists():
        raise _fail(f"no evaluation results in {run_dir}; run `make eval-base` first")
    if (run_dir / "adapter_predictions.jsonl").exists():
        meta = json.loads((run_dir / "base_metrics.json").read_text())["meta"]
        compare_runs(run_dir, load_scenarios(DATA_DIR, meta["split"], meta["limit"]))
    text = build_report(run_dir, train_run)
    (run_dir / "report.md").write_text(text)
    results_file.write_text(text)
    typer.echo(f"wrote {run_dir / 'report.md'} and {results_file}")


@app.command()
def train(
    config: Path = typer.Option(Path("configs/train_qwen3_1_7b.yaml"), help="Training YAML"),
    run_id: str | None = typer.Option(None, help="Run id (default: timestamp + label)"),
) -> None:
    """Run QLoRA training (needs the `ml` extra; 4-bit needs a CUDA GPU)."""
    from payment_agent.training.config import load_train_config, resolve_path

    cfg_path = resolve_path(config)
    if not cfg_path.exists():
        raise _fail(f"config not found: {cfg_path}")
    cfg = load_train_config(cfg_path)
    missing = [
        n for n in ("sft_train.jsonl", "sft_validation.jsonl") if not (DATA_DIR / n).exists()
    ]
    if missing:
        raise _fail("training data missing; run `make data` first")
    from payment_agent.training.trainer import run_training

    run_dir = run_training(cfg, run_id, cfg_path)
    typer.echo(f"training complete: {run_dir}")
    typer.echo(f"adapter: {run_dir / 'adapter'}")


def _service(variant: str, adapter_path: Path | None) -> Any:
    from payment_agent.service import AgentService

    settings = get_settings()
    if variant == "adapter":
        adapter_path = adapter_path or settings.adapter_path
        if adapter_path is None:
            raise _fail(
                "--adapter-path (or PAYMENT_AGENT_ADAPTER_PATH) is required for the adapter"
            )
    elif variant == "base":
        adapter_path = None
    else:
        raise _fail("--variant must be 'base' or 'adapter'")
    return AgentService.from_hf(settings, adapter_path)


def _check_provider(provider: str) -> None:
    if provider not in {"mock", "sepolia"}:
        raise _fail("--provider must be 'mock' or 'sepolia'")


@app.command()
def chat(
    variant: str = typer.Option("adapter", help="base | adapter"),
    provider: str = typer.Option("mock", help="mock | sepolia"),
    adapter_path: Path | None = typer.Option(None),
    once: str | None = typer.Option(None, help="Answer one prompt and exit"),
    as_json: bool = typer.Option(False, "--json", help="Print the full run record"),
) -> None:
    """Interactive chat with the bounded agent (single-turn requests)."""
    from payment_agent.providers.factory import ProviderUnavailableError

    _check_provider(provider)
    service = _service(variant, adapter_path)

    def handle(text: str) -> None:
        try:
            run = service.run(text, variant, provider)
        except ProviderUnavailableError as exc:
            typer.echo(str(exc))
            return
        if as_json:
            _echo_json(run.model_dump(mode="json"))
        else:
            typer.echo(run.user_message)

    if once is not None:
        handle(once)
        return
    typer.echo("Testnet only. This application cannot sign or send transactions. Ctrl-D to exit.")
    while True:
        try:
            text = input("> ")
        except (EOFError, KeyboardInterrupt):
            typer.echo("")
            return
        if text.strip():
            handle(text)


@app.command()
def compare(
    prompt: str = typer.Argument(..., help="Prompt to send to both variants"),
    adapter_path: Path | None = typer.Option(None),
    provider: str = typer.Option("mock", help="mock | sepolia"),
) -> None:
    """Run one prompt through the base model and the adapter (one loaded model, adapter toggled)."""
    _check_provider(provider)
    service = _service("adapter", adapter_path)
    out = {}
    for name in ("base", "adapter"):
        run = service.run(prompt, name, provider)
        out[name] = {
            "response": run.user_message,
            "first_raw": run.first_raw,
            "status": run.status,
            "latency_s": {"first": run.first_latency_s, "post_tool": run.second_latency_s},
        }
    _echo_json(out)


@app.command()
def serve(
    variant: str = typer.Option("adapter", help="Default model selection: base | adapter"),
    provider: str = typer.Option("mock", help="Default provider: mock | sepolia"),
    adapter_path: Path | None = typer.Option(None),
    host: str | None = typer.Option(None, help="Default from GRADIO_SERVER_NAME"),
    port: int | None = typer.Option(None, help="Default from GRADIO_SERVER_PORT (7860)"),
) -> None:
    """Launch the Gradio UI. Without an adapter only the base model is offered."""
    _check_provider(provider)
    from payment_agent.ui.app import launch

    settings = get_settings()
    resolved = (adapter_path or settings.adapter_path) if variant == "adapter" else None
    if variant == "adapter" and resolved is None:
        typer.echo("no adapter configured; serving the base model only", err=True)
    from payment_agent.service import AgentService

    service = AgentService.from_hf(settings, resolved)
    if settings.gradio_server_name == "0.0.0.0" and not (
        settings.gradio_username and settings.gradio_password
    ):
        typer.echo(
            "warning: serving on 0.0.0.0 without GRADIO_USERNAME/GRADIO_PASSWORD; "
            "set both before exposing the port publicly",
            err=True,
        )
    launch(service, settings, host, port, default_provider=provider)


if __name__ == "__main__":
    app()
