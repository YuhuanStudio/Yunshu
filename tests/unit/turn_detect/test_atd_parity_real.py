"""ATD reference parity when the converted checkpoint is present on the M3."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

CHECKPOINT = Path("/Volumes/Micron/models/yunshu-fish/realtime1-mini-atd-8")
FIXTURES = Path("/Volumes/Micron/models/fishaudio/realtime1-mini-atd/examples")
ROOT = Path(__file__).resolve().parents[3]


def test_atd_reference_chunks_on_converted_checkpoint():
    mx = pytest.importorskip("mlx.core")
    if not mx.metal.is_available():
        pytest.skip("needs Metal")
    if not CHECKPOINT.is_dir() or not FIXTURES.is_dir():
        pytest.skip("converted Fish ATD checkpoint and reference fixtures absent")
    result = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts/realmodel/check_fish_atd.py"),
            str(CHECKPOINT),
            str(FIXTURES),
        ],
        cwd=ROOT,
        env={**os.environ, "PYTHONPATH": str(ROOT / "python")},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "raw parity" in result.stdout and "complete" in result.stdout
