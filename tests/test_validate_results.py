from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VALIDATOR = ROOT / "scripts" / "audit" / "validate_results.py"


def _row(gap: float, seed: int = 0) -> dict:
    return {
        "model": "naive",
        "task": "planted",
        "seed": seed,
        "mase_intact": 1.0,
        "mase_swapped": 1.0 + gap,
        "mase_timeperm": 1.0,
        "swap_gap": gap,
        "timeperm_gap": 0.0,
    }


def _write(path: Path, rows: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")


def _run(path: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(VALIDATOR), str(path), "--expected-rows", "2",
         "--expected-models", "1", "--expected-tasks", "1"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )


def test_validator_accepts_clean_bank(tmp_path):
    path = tmp_path / "clean.jsonl"
    _write(path, [_row(0.0, seed=0), _row(0.0, seed=1)])
    proc = _run(path)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads(proc.stdout)
    assert summary["passed"] is True
    assert summary["rows"] == 2


def test_validator_flags_nonzero_blind_control_and_bad_gap(tmp_path):
    path = tmp_path / "bad.jsonl"
    rows = [_row(0.05, seed=0), _row(0.0, seed=1)]
    rows[1]["swap_gap"] = 0.25
    _write(path, rows)
    proc = _run(path)
    assert proc.returncode == 1
    summary = json.loads(proc.stdout)
    assert summary["passed"] is False
    assert any("blind-control" in error for error in summary["errors"])
    assert any("swap_gap !=" in error for error in summary["errors"])
