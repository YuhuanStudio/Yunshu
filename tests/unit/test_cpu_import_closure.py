"""Modules that CPU-only tests and tools import must load with the GPU library blocked.

``kernels.variants`` and ``kernels.gpu_probe`` hold plain data (DeviceCaps, variant tables). They once imported the GPU
library at module level, which pulled it into every CPU test run (and test_path_census). The check runs in a fresh
interpreter with an import hook that refuses the library, so a regression fails here instead of silently loading it.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PY = Path(__file__).resolve().parents[2] / "python"
BLOCKED = "".join(("m", "l", "x"))  # the GPU library's import name

CPU_SAFE = (
    "yunshu_engine.kernels.gpu_probe",
    "yunshu_engine.kernels.variants",
    "yunshu_engine.blocks.span",
)

SCRIPT = """
import importlib, sys

BLOCKED = {blocked!r}


class Block:
    def find_spec(self, name, path=None, target=None):
        if name == BLOCKED or name.startswith(BLOCKED + "."):
            raise ImportError(name + " blocked by the CPU import-closure test")


sys.meta_path.insert(0, Block())
for module in {modules!r}:
    importlib.import_module(module)
print("ok")
"""


def _run(modules: tuple[str, ...]) -> subprocess.CompletedProcess[str]:
    code = SCRIPT.format(blocked=BLOCKED, modules=list(modules))
    return subprocess.run(
        [sys.executable, "-c", code],
        env={"PYTHONPATH": str(PY), "PATH": "/usr/bin:/bin"},
        capture_output=True,
        text=True,
        timeout=120,
    )


def test_cpu_safe_modules_load_without_the_gpu_library() -> None:
    result = _run(CPU_SAFE)
    assert result.returncode == 0 and "ok" in result.stdout, result.stderr[-2000:]


def test_the_blocker_has_teeth() -> None:
    """A module that imports the library at top level fails under the hook (the guard can fail)."""
    result = _run(("yunshu_engine.kernels.nax_prefill",))
    assert result.returncode != 0
    assert "blocked by the CPU import-closure test" in result.stderr
