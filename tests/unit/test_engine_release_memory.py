"""Unload returns the model's memory: load -> concurrent generation -> stop -> active MLX memory back near the baseline, twice in a
row (a swap). Real small checkpoints and a Metal GPU: skipped without them; run through gpuq (``--serving-ok``)."""

from __future__ import annotations

import asyncio
import gc
import os
from pathlib import Path

import pytest

from yunshu_verify import paths as host

mx = pytest.importorskip("mlx.core")


def _small_dir(name: str) -> Path:
    """A small checkpoint: the copy m3run synced under $M3_MODELS, else the models dir of this machine (same rule as test_inkling2_attention._tiny_dir)."""
    root = os.environ.get("M3_MODELS")
    return Path(root) / name if root else Path(f"{host.MODELS_PRIMARY}/{name}")


MODELS = [
    Path(os.environ.get("YUNSHU_REL_A", str(_small_dir("Qwen3.5-2B-MLX-bf16")))),
    Path(os.environ.get("YUNSHU_REL_B", str(_small_dir("Qwen3.5-0.8B-MLX-bf16")))),
]
pytestmark = pytest.mark.skipif(
    not all(m.exists() for m in MODELS) or mx.default_device() != mx.gpu,
    reason="small checkpoints and a Metal GPU required",
)
GIB = 2**30


def _active():
    gc.collect()
    mx.clear_cache()
    return mx.get_active_memory() / GIB


async def _cycle(path):
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    eng = Engine(str(path), EngineConfig(prefill_step_size=512))
    await eng.start()
    held = _active()
    prompts = [f"Count from {i} to {i + 30}, then stop." for i in range(4)]
    outs = await asyncio.gather(
        *[
            eng.generate(
                messages=[{"role": "user", "content": p}],
                max_tokens=24,
                temperature=0.0,
            )
            for p in prompts
        ]
    )
    assert all(outs)
    await eng.stop()
    del eng, outs
    return held


def test_stop_returns_the_models_memory_across_a_swap():
    base = _active()
    loaded = []
    for path in MODELS:
        loaded.append(asyncio.run(_cycle(path)))
        left = _active() - base
        assert left < 2.0, (
            f"after {path.name}: {left:.1f} GiB still active (loaded {loaded[-1] - base:.1f})"
        )
