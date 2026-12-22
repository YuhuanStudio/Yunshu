"""Ten load / unload cycles with a request each end where the first one did (R3 C3-C5).

A production server reloads models for weeks. The bounds are on what one process can account for: Metal active
bytes and the native heap pages (the footprint moves by hundreds of MiB with allocator caches, so it says nothing
here). Needs the tiny Qwen4 checkpoint with an MTP head (``tiny/qwen4_moe``); skipped where it is absent.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path

import pytest

pytest.importorskip("mlx.core")

from yunshu_verify import paths

CYCLES = 10
# Allocator bookkeeping and lazily built one-off tables, not a model.
ACTIVE_SLACK = 16 << 20
HEAP_SLACK = 200 << 20


def _checkpoint() -> Path | None:
    root = Path(os.environ.get("M3_MODELS", paths.MODELS_SECONDARY))
    for model in (root / "tiny" / "qwen4_moe", root / "qwen4_moe"):
        if (model / "model.safetensors").is_file():
            return model
    return None


@pytest.mark.skipif(_checkpoint() is None, reason="tiny/qwen4_moe is not installed")
def test_reload_cycles_return_to_the_first_footprint():
    from scripts.research.reload_census import measure

    rows = asyncio.run(measure(str(_checkpoint()), CYCLES))
    first, last = rows[0], rows[-1]
    assert last["active"] - first["active"] <= ACTIVE_SLACK, rows
    assert last["n_tables"] == first["n_tables"], rows
    assert last["heap"] - first["heap"] <= HEAP_SLACK, rows
