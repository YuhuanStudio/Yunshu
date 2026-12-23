"""scripts/research/fish_voice_check.py parses its arguments without a server."""

import subprocess
import sys
from pathlib import Path

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts" / "research" / "fish_voice_check.py"
)


def test_help():
    out = subprocess.run(
        [sys.executable, str(SCRIPT), "--help"], capture_output=True, text=True
    )
    assert out.returncode == 0 and "--clip" in out.stdout
