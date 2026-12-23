"""What must start without loading MLX (B-342): the CLI, the console and the helpers they import.

A stray top-level import costs every `yunshu` command seconds, and the console must never hold Metal."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "code",
    [
        "import yunshu_engine.apc.disk_budget, yunshu_engine.apc.fingerprint, yunshu_engine.apc.cache_gc",
        "import yunshu_console.app, yunshu_console.cli, yunshu_console.poller",
        "import yunshu_cli, yunshu_client, yunshu_common.keys",
        "from typer.testing import CliRunner\n"
        "from yunshu_cli import app\n"
        "for args in (['--help'], ['config', 'path'], ['keys', 'list'], ['launch', 'list'], ['completion', 'zsh']):\n"
        "    r = CliRunner().invoke(app, args)\n"
        "    assert r.exit_code == 0, (args, r.output)",
    ],
    ids=["apc-helpers", "console", "cli-import", "cli-commands"],
)
def test_no_mlx_is_loaded(code, tmp_path):
    env = {**os.environ, "HOME": str(tmp_path), "PYTHONPATH": str(ROOT / "python")}
    check = (
        "\nimport sys\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in ('mlx', 'mlx_lm', 'mlx_vlm'))\n"
        "assert not loaded, loaded[:5]"
    )
    r = subprocess.run(
        [sys.executable, "-c", code + check],
        env=env,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert r.returncode == 0, r.stderr[-2000:]
