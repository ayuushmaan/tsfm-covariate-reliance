"""Merge remote full-sweep chunk banks into one auditable JSONL.

Default input: results/raw_chunks/full_*.jsonl
Default output: results/full_sweep.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

MODEL_ALIASES = {
    "tirex": "tirex2",
    "c2synth": "chronos2_synth",
    "chronos-2": "chronos2",
    "chronos2-synth": "chronos2_synth",
}
CHUNK_RE = re.compile(r"full_(F\d+[A-Za-z]?|m5_1D)\.jsonl$")


def _chunk_name(path: Path) -> str:
    match = CHUNK_RE.search(path.name)
    return match.group(1) if match else path.stem


def _normalize(row: dict, chunk: str) -> dict:
    out = dict(row)
    out["model"] = MODEL_ALIASES.get(str(row.get("model", "")), row.get("model"))
    out.setdefault("mode", "real")
    out["chunk"] = chunk
    return out


def merge(input_dir: Path, output: Path, keep_first: bool) -> dict:
    paths = sorted(input_dir.glob("full_*.jsonl"))
    rows: list[dict] = []
    by_key: dict[tuple[str, str, int], list[str]] = defaultdict(list)
    for path in paths:
        chunk = _chunk_name(path)
        with path.open("r", encoding="utf-8-sig") as handle:
            for lineno, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                row = _normalize(json.loads(line), chunk)
                key = (row["model"], row["task"], int(row["seed"]))
                by_key[key].append(f"{chunk}:{lineno}")
                rows.append(row)

    duplicates = {f"{key}": locations for key, locations in by_key.items() if len(locations) > 1}
    summary = {
        "input_dir": str(input_dir),
        "chunks": [_chunk_name(path) for path in paths],
        "rows": len(rows),
        "unique_keys": len(by_key),
        "models": sorted({row["model"] for row in rows}),
        "tasks": len({row["task"] for row in rows}),
        "duplicates": duplicates,
        "passed": not duplicates,
    }
    if duplicates and not keep_first:
        return summary
    if keep_first:
        seen = set()
        rows = [row for row in rows if not (
            (key := (row["model"], row["task"], int(row["seed"]))) in seen or seen.add(key)
        )]
        summary["rows_written"] = len(rows)
        summary["passed"] = True
    else:
        summary["rows_written"] = len(rows)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", nargs="?", default="results/raw_chunks")
    parser.add_argument("--out", default="results/full_sweep.jsonl")
    parser.add_argument("--keep-first", action="store_true")
    args = parser.parse_args()
    input_dir = Path(args.input_dir)
    if not input_dir.exists():
        raise SystemExit(f"missing input directory: {input_dir}")
    summary = merge(input_dir, Path(args.out), args.keep_first)
    print(json.dumps(summary, indent=2))
    if not summary["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
