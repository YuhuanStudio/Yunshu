"""Engine.stop() gives the weights back: after stop, drop and one collection, MLX active memory is where it was before load.

A tiny random ``qwen3`` checkpoint with the real Qwen tokenizer on CPU (skipped without the vocabulary GGUF); the model is
~40 MB, so a retained model shows far above the allowance. On failure the message names who still holds the arrays
(``memory_census``) so the leak is found by what the report says."""

from __future__ import annotations

import asyncio
import gc

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_lm")

from tests.support.cpu_models import build_qwen3_dir, qwen_vocab_gguf, session_dir

ALLOWANCE = 4 << 20  # allocator bookkeeping and the generation's last buffers


@pytest.fixture(autouse=True)
def cpu_device():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


def _active() -> int:
    mx.synchronize()
    mx.clear_cache()
    gc.collect()
    return int(mx.get_active_memory())


@pytest.mark.skipif(
    qwen_vocab_gguf() is None,
    reason="Qwen vocab GGUF absent: run `python -m tests.unit.cpu_models`",
)
def test_stop_returns_the_weights():
    from yunshu_engine.batch_runner import RunStats
    from yunshu_engine.engine import Engine
    from yunshu_engine.memory_census import census

    path = build_qwen3_dir(session_dir("qwen3-unload"), vocab_size=151936)

    async def cycle() -> tuple[int, int, int]:
        before = _active()
        eng = Engine(str(path))
        await eng.start()
        ids = eng._tokenizer.encode("hello there, how are you today?")
        list(
            eng._batch_runner.iter_tokens(
                ids, max_tokens=4, stats=RunStats(), allow_draft=False
            )
        )
        loaded = _active()
        await eng.stop()
        del eng, ids
        # callbacks the loop still holds from the last request run on its next turns
        await asyncio.sleep(0.2)
        return before, loaded, _active()

    results = [asyncio.run(cycle()) for _ in range(2)]
    for before, loaded, _after in results:
        assert loaded - before > 20 << 20, (
            "the tiny model did not show in active memory: the check measures nothing"
        )
    first, second = results
    held = second[2] - second[0]
    if held > ALLOWANCE:
        report = census(min_mib=1)
        pytest.fail(
            f"stop() left {held / 1e6:.1f} MB resident (loaded {(second[1] - second[0]) / 1e6:.1f} MB): {report}"
        )
    assert second[2] <= first[2] + ALLOWANCE, (
        "a second load/unload cycle grew the resident memory"
    )


@pytest.mark.skipif(
    qwen_vocab_gguf() is None,
    reason="Qwen vocab GGUF (llama.cpp ggml-vocab-qwen2.gguf) absent: run `python -m tests.support.cpu_models`",
)
def test_stop_drops_the_pooled_buffers_of_finished_replies():
    """The restore pool is process-wide and only the idle trim emptied it: after an unload it kept a reply's K/V
    (32 MiB for a 0.8B model on every other reload cycle)."""
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import buffer_cache

    path = build_qwen3_dir(session_dir("qwen3-pool"), vocab_size=151936)

    async def cycle() -> int:
        eng = Engine(str(path))
        await eng.start()
        buffer_cache._RESTORE_BUFFERS.append(mx.zeros((1024, 1024)))
        await eng.stop()
        return buffer_cache.restore_buffer_bytes()

    assert asyncio.run(cycle()) == 0
