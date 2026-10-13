"""Build artifacts/evaluation/<run_id>/report.md and RESULTS.md (thin wrapper over the CLI)."""

from __future__ import annotations

import argparse
from pathlib import Path

from payment_agent.cli import app


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default="main")
    parser.add_argument("--train-run", type=Path, default=None, help="artifacts/models/<run>")
    args = parser.parse_args()
    argv = ["report", "--run-id", args.run_id]
    if args.train_run is not None:
        argv += ["--train-run", str(args.train_run)]
    app(argv, standalone_mode=False)


if __name__ == "__main__":
    main()
