from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REBUILD = ROOT / "scripts" / "audit" / "rebuild_artifacts.py"


def _row(model: str, task: str, seed: int, gap: float) -> dict:
    return {
        "model": model,
        "task": task,
        "seed": seed,
        "mase_intact": 1.0,
        "mase_swapped": 1.0 + gap,
        "mase_timeperm": 1.0,
        "swap_gap": gap,
        "timeperm_gap": 0.0,
    }


def test_rebuild_artifacts_writes_tables_and_summary(tmp_path):
    bank = tmp_path / "full.jsonl"
    rows = [
        _row("chronos2", "epf_np", 0, 0.4),
        _row("chronos2", "epf_np", 1, 0.6),
        _row("bolt", "epf_np", 0, 0.0),
        _row("bolt", "epf_np", 1, 0.0),
    ]
    bank.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    out = tmp_path / "rebuilt"
    proc = subprocess.run(
        [sys.executable, str(REBUILD), str(bank), "--out", str(out)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    table = (out / "table_full.csv").read_text(encoding="utf-8").splitlines()
    assert len(table) == 3
    assert "epf_np,EPF price,bolt" in table[1] or "epf_np,EPF price,bolt" in table[2]
    summary = json.loads((out / "artifact_summary.json").read_text(encoding="utf-8"))
    assert summary["rows"] == 4
    assert summary["blind_rows"] == 2
    assert summary["nonzero_blind_rows"] == 0
    assert summary["max_gap_cell"]["model"] == "chronos2"
