from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env() -> dict[str, str]:
    env = os.environ.copy()
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    return env


def test_run_night1_dry_cli_banks_rows_without_downloads(tmp_path):
    out = tmp_path / "dry.jsonl"
    proc = subprocess.run(
        [sys.executable, "experiments/run_night1.py", "--mode", "dry", "--seeds", "0", "--out", str(out)],
        cwd=ROOT,
        env=_env(),
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2
    assert {row["model"] for row in rows} == {"naive", "oracle"}
    assert all(row["mode"] == "dry" for row in rows)
    assert all(row["task"] == "planted_dry" for row in rows)
    by_model = {row["model"]: row for row in rows}
    assert by_model["oracle"]["swap_gap"] > 0.01
    assert abs(by_model["naive"]["swap_gap"]) < 1e-9
    assert "no downloads performed" in proc.stdout


def test_run_night1_dry_cli_resume_skips_existing_rows(tmp_path):
    out = tmp_path / "dry.jsonl"
    cmd = [sys.executable, "experiments/run_night1.py", "--mode", "dry", "--seeds", "0", "--out", str(out)]
    first = subprocess.run(cmd, cwd=ROOT, env=_env(), capture_output=True, text=True)
    assert first.returncode == 0, first.stdout + first.stderr
    second = subprocess.run(cmd + ["--resume"], cwd=ROOT, env=_env(), capture_output=True, text=True)
    assert second.returncode == 0, second.stdout + second.stderr
    assert "resume skipped all rows" in second.stdout
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
