"""Importing the REPL module has no side effects; the pool hooks container deletion on first use."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CODE = """
import atexit
from yunshu_gateway.sandbox import containers, repl
assert repl._pool is None and containers._delete_hooks == []
pool = repl.get_pool()
assert repl.get_pool() is pool
assert containers._delete_hooks == [pool.forget]
print("ok")
"""


def test_pool_is_created_and_hooked_on_first_use_only():
    out = subprocess.run(
        [sys.executable, "-c", CODE],
        cwd=ROOT,
        env={"PYTHONPATH": f"{ROOT}/python", "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == "ok"
