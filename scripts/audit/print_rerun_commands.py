"""Print the full-rerun commands for every sweep chunk.

Usage:
    python scripts/audit/print_rerun_commands.py
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RERUN_EXCLUDE = {"F5B", "F6B"}


def _load_cli():
    path = ROOT / "experiments" / "run_night1.py"
    spec = importlib.util.spec_from_file_location("run_night1_cli", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def commands() -> list[str]:
    cli = _load_cli()
    models = " ".join(cli.SUPPORTED_MODELS)
    lines = []
    for chunk, spec in cli.CHUNKS.items():
        if chunk in RERUN_EXCLUDE:
            continue
        _, _, seeds, max_context, subsample = spec
        seed_arg = " ".join(str(seed) for seed in seeds)
        line = (
            f"python experiments/run_night1.py --mode real --models {models} "
            f"--chunks {chunk} --seeds {seed_arg} --max-context {max_context} "
            f"--out results/raw_chunks/full_{chunk}.jsonl"
        )
        if subsample is not None:
            line += f" --subsample {subsample}"
        lines.append(line)
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    for line in commands():
        print(line + (" --resume" if args.resume else ""))


if __name__ == "__main__":
    main()
