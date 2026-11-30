from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MERGER = ROOT / "scripts" / "audit" / "merge_sweep_chunks.py"


def _row(model: str, task: str, seed: int) -> dict:
    return {
        "model": model,
        "task": task,
        "seed": seed,
        "mase_intact": 1.0,
        "mase_swapped": 1.2,
        "mase_timeperm": 1.1,
        "swap_gap": 0.2,
        "timeperm_gap": 0.1,
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def test_merge_normalizes_aliases_and_records_chunks(tmp_path):
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    _write(chunks / "full_F1.jsonl", [_row("tirex", "task_a", 0)])
    _write(chunks / "full_F2.jsonl", [_row("c2synth", "task_b", 1)])
    out = tmp_path / "merged.jsonl"
    proc = subprocess.run(
        [sys.executable, str(MERGER), str(chunks), "--out", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [row["model"] for row in rows] == ["tirex2", "chronos2_synth"]
    assert [row["chunk"] for row in rows] == ["F1", "F2"]
    assert all(row["mode"] == "real" for row in rows)


def test_merge_flags_duplicate_keys_until_keep_first(tmp_path):
    chunks = tmp_path / "chunks"
    chunks.mkdir()
    _write(chunks / "full_F5.jsonl", [_row("bolt", "task_a", 0)])
    _write(chunks / "full_F5B.jsonl", [_row("bolt", "task_a", 0)])
    out = tmp_path / "merged.jsonl"
    base = [sys.executable, str(MERGER), str(chunks), "--out", str(out)]
    first = subprocess.run(base, cwd=ROOT, capture_output=True, text=True)
    assert first.returncode == 1
    summary = json.loads(first.stdout)
    assert summary["passed"] is False
    assert len(summary["duplicates"]) == 1
    second = subprocess.run(base + ["--keep-first"], cwd=ROOT, capture_output=True, text=True)
    assert second.returncode == 0, second.stdout + second.stderr
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 1
    assert rows[0]["chunk"] == "F5"
