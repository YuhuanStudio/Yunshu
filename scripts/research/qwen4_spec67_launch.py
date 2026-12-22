"""``yunshu serve`` with the quality gate's teacher-forcing hooks installed first (``scripts/kldcap/qhooks.py``), for whatever
source tree ``PYTHONPATH`` names. ``QH_DIR``: where the plan is read and the records are written; ``QH_HOOKS``: the kldcap dir."""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path

if __name__ == "__main__":
    sys.path.append(os.environ["QH_HOOKS"])
    import qhooks

    qhooks.install("base", "qwen4", Path(os.environ["QH_DIR"]), ("id",), mode="base")
    sys.argv = ["yunshu", *sys.argv[1:]]
    runpy.run_module("yunshu_cli", run_name="__main__")
