"""A text-mode hybrid (mlx-lm Qwen3.5: recurrent + full-attention layers) stores its reply cache and the next turn reuses it.

Upstream's clone of mlx-lm's ``ArraysCache`` read a ``meta_state`` it does not have; the store failed (logged, swallowed)
and every text-only hybrid lost next-turn prefix reuse."""

from __future__ import annotations

import json

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import os
from pathlib import Path

from tests.unit.cpu_models import session_dir

TINY = Path(os.environ.get("YUNSHU_TINY_QWEN35", "/Volumes/Micron/models/tiny/qwen35"))


@pytest.fixture
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def test_cloning_an_mlx_lm_arrays_cache_keeps_its_state(cpu_device):
    from mlx_lm.models.cache import ArraysCache

    from yunshu_engine.kernels import cache_restore

    cache_restore.install()
    from mlx_vlm import apc_adapters

    c = ArraysCache(2)
    c[0] = mx.arange(6, dtype=mx.float32).reshape(1, 2, 3)
    c[1] = mx.ones((1, 4), dtype=mx.float32)
    targets: list = []
    out = apc_adapters.clone_cache_entry(
        c, min_capacity_tokens=None, eval_targets=targets
    )
    assert type(out) is ArraysCache
    assert out is not c and out[0] is not c[0]
    assert mx.array_equal(out[0], c[0]).item() and mx.array_equal(out[1], c[1]).item()


def _text_copy(name: str) -> Path:
    """The tiny hybrid checkpoint as a text-only directory (weights and tokenizer linked, vision config dropped)."""
    dst = session_dir(name)
    dst.mkdir(parents=True)
    for f in TINY.iterdir():
        if f.name != "config.json" and f.is_file():
            (dst / f.name).symlink_to(f)
    cfg = json.loads((TINY / "config.json").read_text())
    cfg.pop("vision_config", None)
    cfg["architectures"] = ["Qwen3_5ForCausalLM"]
    (dst / "config.json").write_text(json.dumps(cfg))
    return dst


@pytest.mark.skipif(not TINY.is_dir(), reason="tiny qwen35 checkpoint absent (GPU job)")
def test_text_hybrid_turn_two_reuses_the_reply_cache_and_equals_a_cold_run():
    from yunshu_engine import fallbacks
    from yunshu_engine.vlm_engine import VLMEngine

    path = _text_copy("qwen35-text-hybrid")

    def engine():
        eng = VLMEngine(str(path), text_mode=True)
        eng.load()
        return eng

    import asyncio

    def chat(eng, messages):
        return asyncio.run(
            eng.generate(
                messages=messages,
                max_tokens=6,
                temperature=0.0,
                enable_thinking=False,
            )
        )

    fallbacks.reset()
    warm = engine()
    turn1 = [{"role": "user", "content": "hello there, how are you today? " * 8}]
    first = chat(warm, turn1)
    turn2 = [
        *turn1,
        {"role": "assistant", "content": first["text"]},
        {"role": "user", "content": "and then what?"},
    ]
    hit = chat(warm, turn2)
    assert "apc_store_failed" not in fallbacks.counts()
    assert hit["cached_tokens"] > 0

    cold = chat(engine(), turn2)
    assert cold["cached_tokens"] == 0
    assert hit["text"] == cold["text"]
