from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRINTER = ROOT / "scripts" / "audit" / "print_rerun_commands.py"


def test_rerun_commands_cover_all_chunks_and_models():
    proc = subprocess.run(
        [sys.executable, str(PRINTER)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    lines = [line for line in proc.stdout.splitlines() if line.strip()]
    assert len(lines) == 11
    assert all("--mode real" in line for line in lines)
    assert all("chronos2_synth" in line for line in lines)
    assert any("--chunks F0a" in line for line in lines)
    assert any("--chunks F9" in line for line in lines)
    assert not any("--chunks F5B" in line for line in lines)
    assert not any("--chunks F6B" in line for line in lines)


def test_rerun_commands_can_enable_resume():
    proc = subprocess.run(
        [sys.executable, str(PRINTER), "--resume"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert all(line.endswith("--resume") for line in proc.stdout.splitlines() if line.strip())
