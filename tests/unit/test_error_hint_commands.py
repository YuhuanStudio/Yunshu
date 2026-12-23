"""Commands offered in error hints must actually exist."""

import os
import re
import subprocess
import sys
from pathlib import Path

from yunshu_gateway.error_hints import _RULES


def test_hint_commands_exist_and_install_into_project(tmp_path):
    root = Path(__file__).resolve().parents[2]
    hints = "\n".join(rule[2] for rule in _RULES)
    hints += (root / "python/yunshu_engine/asr_engine.py").read_text()
    commands = re.findall(r"`(yunshu(?: [a-z-]+)+)(?: <[^`]+>)?`", hints)
    assert commands
    env = {**os.environ, "HOME": str(tmp_path)}
    for command in commands:
        result = subprocess.run(
            [sys.executable, "-m", "yunshu_cli", *command.split()[1:], "--help"],
            env=env,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert result.returncode == 0, (command, result.stderr)
    assert not re.search(r"pip install", hints)
