"""Command-line interface. Model-dependent commands arrive in Milestones 4-7."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import typer

from payment_agent.settings import PROJECT_ROOT, get_settings

app = typer.Typer(add_completion=False, help="Testnet Payment Agent")

DATA_DIR = PROJECT_ROOT / "data" / "generated"


@app.command()
def doctor() -> None:
    """Environment diagnostic (CPU-side checks; GPU checks are added with the ML milestones)."""
    settings = get_settings()
    checks: dict[str, str] = {
        "python": sys.version.split()[0],
        "provider": settings.provider,
        "fixtures_present": str(settings.fixtures_path.exists()),
    }
    try:
        import web3

        checks["web3"] = web3.__version__
    except ImportError:
        checks["web3"] = "MISSING"
    import pydantic

    checks["pydantic"] = pydantic.VERSION
    typer.echo(json.dumps(checks, indent=2))
    if "MISSING" in checks.values() or checks["fixtures_present"] != "True":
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


def _not_yet(name: str) -> None:
    typer.echo(f"`{name}` is not implemented yet (Milestones 4-7).", err=True)
    raise typer.Exit(2)


@app.command()
def evaluate() -> None:
    """Evaluate a model variant (Milestone 4/6)."""
    _not_yet("evaluate")


@app.command()
def train() -> None:
    """Run QLoRA training (Milestone 5)."""
    _not_yet("train")


@app.command()
def chat() -> None:
    """Interactive chat (Milestone 4+)."""
    _not_yet("chat")


@app.command()
def serve() -> None:
    """Launch the Gradio UI (Milestone 7)."""
    _not_yet("serve")


if __name__ == "__main__":
    app()
