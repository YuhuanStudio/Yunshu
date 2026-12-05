"""Importing the APC disk helpers (gateway / CLI startup path) must not load mlx or numpy."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize(
    "target",
    [
        "yunshu_engine.apc",
        "yunshu_engine.apc.disk_budget",
        "yunshu_engine.apc.fingerprint",
        "yunshu_engine.apc.cache_gc",
    ],
)
def test_import_does_not_load_heavy_modules(target):
    code = (
        f"import sys, {target}; "
        "loaded = [m for m in ('mlx', 'mlx.core', 'numpy', 'xxhash') if m in sys.modules]; "
        "assert not loaded, loaded"
    )
    env = {"PYTHONPATH": str(ROOT / "python"), "PATH": "/usr/bin:/bin"}
    child = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
        env=env,
    )
    assert child.returncode == 0, child.stderr
