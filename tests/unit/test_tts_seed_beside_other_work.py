"""A seeded speech request is the same whatever else draws random numbers between two of its steps."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from yunshu_engine import tts_engine

mx = pytest.importorskip("mlx.core")


class Speaker:
    """A sampled speech model: each chunk is drawn from MLX's global random state, as the upstream samplers do."""

    config = SimpleNamespace(model_type="outetts")
    sample_rate = 24000

    def generate(self, text, verbose=False, **_):
        for _i in range(4):
            yield SimpleNamespace(
                audio=mx.random.uniform(-0.5, 0.5, (64,)).tolist(), token_count=1
            )


def _engine():
    engine = tts_engine.TTSEngine.__new__(tts_engine.TTSEngine)
    engine.__dict__.update(
        _model=Speaker(),
        _started=True,
        _executor=ThreadPoolExecutor(max_workers=1),
        _stats_lock=threading.Lock(),
        _stream_count=0,
        _total_stream_ms=0.0,
        _synth_count=0,
        _total_synth_ms=0.0,
    )
    return engine


def _stepped(between):
    """``run_stepped`` on this thread, with ``between`` run before every step: the other work of the MLX thread."""

    async def run(_engine, make_gen, cancel_event=None, **_kw):
        gen = make_gen()
        while True:
            between()
            try:
                next(gen)
            except StopIteration as stop:
                return stop.value

    return run


async def _speak(monkeypatch, between, **kwargs):
    monkeypatch.setattr("yunshu_engine.engine_work.run_stepped", _stepped(between))
    return bytes(await _engine().synthesize("hello", **kwargs))


async def test_a_seeded_reply_is_the_same_beside_other_work(monkeypatch):
    alone = await _speak(monkeypatch, lambda: None, seed=7)
    beside = await _speak(
        monkeypatch, lambda: mx.random.uniform(shape=(3,)).tolist(), seed=7
    )
    assert beside == alone
    reseeded = await _speak(monkeypatch, lambda: mx.random.seed(123), seed=7)
    assert reseeded == alone


async def test_a_seeded_reply_leaves_the_other_work_its_own_draws(monkeypatch):
    mx.random.seed(5)
    expected = [mx.random.uniform(shape=(3,)).tolist() for _ in range(2)]
    mx.random.seed(5)
    got = [mx.random.uniform(shape=(3,)).tolist()]
    await _speak(monkeypatch, lambda: None, seed=7)
    got.append(mx.random.uniform(shape=(3,)).tolist())
    assert got == expected


async def test_an_unseeded_reply_still_varies(monkeypatch):
    mx.random.seed(1)
    first = await _speak(monkeypatch, lambda: None)
    second = await _speak(monkeypatch, lambda: None)
    assert first != second


async def test_a_seeded_stream_is_the_same_beside_other_work():
    async def stream(between):
        chunks, engine = [], _engine()
        async for chunk in engine.synthesize_stream("hello", seed=7):
            # other work runs on the engine's own thread, between two of its chunks
            engine._executor.submit(between).result()
            chunks.append(chunk["audio"])
        return b"".join(chunks)

    alone = await stream(lambda: None)
    assert await stream(lambda: mx.random.uniform(shape=(3,)).tolist()) == alone
