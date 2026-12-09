"""Validate the full per-(model, task, seed) sweep bank before paper regeneration.

Expected location: results/full_sweep.jsonl

Usage:
    python scripts/audit/validate_results.py results/full_sweep.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path

REQUIRED = [
    "model", "task", "seed", "mase_intact", "mase_swapped", "mase_timeperm",
    "swap_gap", "timeperm_gap",
]
FLOAT_FIELDS = ["mase_intact", "mase_swapped", "mase_timeperm", "swap_gap", "timeperm_gap"]
BLIND_MODELS = {"bolt", "chronos-bolt-small", "tirex2", "moirai2", "naive"}


def _finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def validate(path: Path, expected_rows: int, expected_models: int, expected_tasks: int) -> dict:
    errors: list[str] = []
    rows: list[dict] = []
    seen: dict[tuple[str, str, int], int] = {}

    with path.open("r", encoding="utf-8-sig") as handle:
        for lineno, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                errors.append(f"line {lineno}: invalid JSON ({exc.msg})")
                continue
            missing = [key for key in REQUIRED if key not in row]
            if missing:
                errors.append(f"line {lineno}: missing {missing}")
                continue
            if not isinstance(row["model"], str) or not isinstance(row["task"], str):
                errors.append(f"line {lineno}: model/task must be strings")
                continue
            if not isinstance(row["seed"], int) or isinstance(row["seed"], bool):
                errors.append(f"line {lineno}: seed must be an integer")
                continue
            bad_floats = [key for key in FLOAT_FIELDS if not _finite(row[key])]
            if bad_floats:
                errors.append(f"line {lineno}: non-finite {bad_floats}")
                continue
            swap_gap = float(row["swap_gap"])
            timeperm_gap = float(row["timeperm_gap"])
            calc_swap = float(row["mase_swapped"]) - float(row["mase_intact"])
            calc_timeperm = float(row["mase_timeperm"]) - float(row["mase_intact"])
            if abs(swap_gap - calc_swap) > 1e-6:
                errors.append(f"line {lineno}: swap_gap != mase_swapped - mase_intact")
            if abs(timeperm_gap - calc_timeperm) > 1e-6:
                errors.append(f"line {lineno}: timeperm_gap != mase_timeperm - mase_intact")
            key = (row["model"], row["task"], row["seed"])
            if key in seen:
                errors.append(f"line {lineno}: duplicate key {key}, first at line {seen[key]}")
            else:
                seen[key] = lineno
            rows.append(row)

    model_counts = Counter(row["model"] for row in rows)
    task_counts = Counter(row["task"] for row in rows)
    seed_counts = Counter(row["seed"] for row in rows)
    mode_counts = Counter(row.get("mode", "unknown") for row in rows)

    if len(rows) != expected_rows:
        errors.append(f"row count {len(rows)} != expected {expected_rows}")
    if len(model_counts) != expected_models:
        errors.append(f"model count {len(model_counts)} != expected {expected_models}")
    if len(task_counts) != expected_tasks:
        errors.append(f"task count {len(task_counts)} != expected {expected_tasks}")

    blind_rows = [row for row in rows if row["model"].lower() in BLIND_MODELS]
    nonzero_blind = [row for row in blind_rows if abs(float(row["swap_gap"])) > 1e-9]
    if blind_rows and nonzero_blind:
        errors.append(f"{len(nonzero_blind)} blind-control rows have non-zero swap_gap")

    summary = {
        "path": str(path),
        "rows": len(rows),
        "models": len(model_counts),
        "tasks": len(task_counts),
        "seeds": sorted(seed_counts),
        "modes": dict(mode_counts),
        "blind_rows": len(blind_rows),
        "nonzero_blind_rows": len(nonzero_blind),
        "model_counts": dict(sorted(model_counts.items())),
        "errors": errors,
        "passed": not errors,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", nargs="?", default="results/full_sweep.jsonl")
    parser.add_argument("--expected-rows", type=int, default=940)
    parser.add_argument("--expected-models", type=int, default=10)
    parser.add_argument("--expected-tasks", type=int, default=46)
    parser.add_argument("--summary", default=None)
    args = parser.parse_args()

    path = Path(args.path)
    if not path.exists():
        raise SystemExit(f"missing result bank: {path}")
    summary = validate(path, args.expected_rows, args.expected_models, args.expected_tasks)
    print(json.dumps(summary, indent=2))
    if args.summary:
        out = Path(args.summary)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
