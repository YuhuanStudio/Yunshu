"""A text-mode hybrid (mlx-lm Qwen3.5: recurrent + full-attention layers) stores its reply cache and the next turn reuses it.

Upstream's clone of mlx-lm's ``ArraysCache`` read a ``meta_state`` it does not have; the store failed (logged, swallowed)
and every text-only hybrid lost next-turn prefix reuse."""

from __future__ import annotations

import json

import pytest

from yunshu_verify import paths as host

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

import os
from pathlib import Path

from tests.support.cpu_models import session_dir

TINY = Path(os.environ.get("YUNSHU_TINY_QWEN35", str(host.TINY_ROOT / "qwen35")))


@pytest.fixture(autouse=True)
def _no_ssd_tier(monkeypatch):
    """A cold engine must not read the checkpoints another engine wrote; the restart test turns the tier on itself."""
    monkeypatch.setenv("YUNSHU_APC_DISK", "0")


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


def _text_copy(name: str, strip_history_think: bool = False) -> Path:
    """The tiny hybrid checkpoint as a text-only directory (weights and tokenizer linked, vision config dropped).

    ``strip_history_think`` renders history assistant turns without the <think> block, as the Qwen3.5 chat template does for
    every turn before the last user message."""
    dst = session_dir(name)
    dst.mkdir(parents=True)
    skip = {"config.json"}
    if strip_history_think:
        skip |= {"tokenizer_config.json", "chat_template.jinja"}
    for f in TINY.iterdir():
        if f.name not in skip and f.is_file():
            (dst / f.name).symlink_to(f)
    if strip_history_think:
        tok = json.loads((TINY / "tokenizer_config.json").read_text())
        template = tok["chat_template"]
        old = "preserve_thinking is undefined or preserve_thinking is true or loop.index0 > ns.last_query_index"
        assert old in template
        tok["chat_template"] = template.replace(
            old, "loop.index0 > ns.last_query_index"
        )
        (dst / "tokenizer_config.json").write_text(json.dumps(tok))
    cfg = json.loads((TINY / "config.json").read_text())
    cfg.pop("vision_config", None)
    cfg["architectures"] = ["Qwen3_5ForCausalLM"]
    (dst / "config.json").write_text(json.dumps(cfg))
    return dst


@pytest.mark.skipif(not TINY.is_dir(), reason="tiny qwen35 checkpoint absent (GPU job)")
def test_text_hybrid_turn_two_reuses_the_reply_cache_and_equals_a_cold_run():
    from yunshu_engine import fallbacks
    from yunshu_engine.engine import Engine as VLMEngine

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
    cold = chat(engine(), turn2)
    assert cold["cached_tokens"] == 0
    assert hit["text"] == cold["text"]


@pytest.mark.skipif(not TINY.is_dir(), reason="tiny qwen35 checkpoint absent (GPU job)")
def test_text_hybrid_follow_up_that_drops_the_history_think_block_equals_cold():
    """The history assistant turn is rendered without <think>, so turn 2 diverges from turn 1's stored sequence at the assistant turn's start.

    The turn start is a cut only where the prefill is split-invariant (alignment 64); this text hybrid is not, so turn 2
    is a cold prefill and equals the cold engine."""
    import asyncio

    from yunshu_engine import fallbacks
    from yunshu_engine.engine import Engine as VLMEngine

    path = _text_copy("qwen35-text-strip", strip_history_think=True)

    def engine():
        eng = VLMEngine(str(path), text_mode=True)
        eng.load()
        return eng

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
    turn1 = [{"role": "user", "content": "hello there, how are you today? " * 12}]
    first = chat(warm, turn1)
    turn2 = [
        *turn1,
        {"role": "assistant", "content": first["text"] or "fine"},
        {"role": "user", "content": "and then what?"},
    ]
    hit = chat(warm, turn2)
    assert "apc_store_failed" not in fallbacks.counts()
    cold = chat(engine(), turn2)
    assert cold["cached_tokens"] == 0
    assert hit["text"] == cold["text"]


@pytest.mark.skipif(not TINY.is_dir(), reason="tiny qwen35 checkpoint absent (GPU job)")
def test_text_hybrid_checkpoint_survives_a_restart_through_the_ssd_tier(monkeypatch):
    """The recurrent layer is mlx-lm's ArraysCache; the SSD tier writes it and reads it back, so a fresh engine on the
    same directory restores the prompt from disk and answers as a cold run does."""
    import asyncio

    from yunshu_engine import fallbacks
    from yunshu_engine.engine import Engine as VLMEngine

    path = _text_copy("qwen35-text-ssd")
    disk_dir = session_dir("qwen35-text-ssd-apc")
    disk_dir.mkdir(parents=True)
    monkeypatch.setenv("YUNSHU_APC_DISK", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", str(disk_dir))
    monkeypatch.setenv("YUNSHU_APC_PERSIST", "store")

    def chat(eng, messages):
        return asyncio.run(
            eng.generate(
                messages=messages,
                max_tokens=6,
                temperature=0.0,
                enable_thinking=False,
            )
        )

    def engine():
        eng = VLMEngine(str(path), text_mode=True)
        eng.load()
        return eng

    messages = [{"role": "user", "content": "hello there, how are you today? " * 12}]
    fallbacks.reset()
    first = engine()
    cold = chat(first, messages)
    assert cold["cached_tokens"] == 0
    first._apc_backend.disk.flush()
    assert list(disk_dir.rglob("*.safetensors")), "no checkpoint reached the SSD tier"
    asyncio.run(first.stop())

    second = engine()  # a new manager: nothing in RAM
    again = chat(second, messages)
    assert again["cached_tokens"] > 0
    assert again["text"] == cold["text"]
    assert "apc_store_failed" not in fallbacks.counts()
