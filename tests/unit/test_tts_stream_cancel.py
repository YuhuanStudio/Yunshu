"""R28: TTS stream cancel is cooperative at chunk granularity, and a stalled
client never pins the shared executor for long."""

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine import tts_engine


class _Model:
    sample_rate = 24000

    def __init__(self, n=500):
        self.n = n
        self.computed = 0

    def generate(self, text, verbose=False):  # signature only
        raise AssertionError

    def stream_generate(self, text, verbose=False):
        for _ in range(self.n):
            self.computed += 1  # a "forward" happened
            yield SimpleNamespace(audio=np.zeros(16, dtype=np.float32), text="x")


def _engine(model):
    eng = tts_engine.TTSEngine.__new__(tts_engine.TTSEngine)
    eng._model = model
    eng._executor = ThreadPoolExecutor(max_workers=1)
    eng._stats_lock = threading.Lock()
    eng._stream_count = 0
    eng._total_stream_ms = 0.0
    return eng


@pytest.mark.asyncio
async def test_cancel_before_start_computes_no_chunk():
    model = _Model()
    eng = _engine(model)
    ev = asyncio.Event()
    ev.set()
    chunks = [c async for c in eng.synthesize_stream("hi", cancel_event=ev)]
    eng._executor.shutdown(wait=True)
    assert model.computed == 0
    assert all(not c.get("audio") for c in chunks)


@pytest.mark.asyncio
async def test_stalled_client_releases_executor_quickly():
    model = _Model(n=500)
    eng = _engine(model)
    agen = eng.synthesize_stream("hi")
    await agen.__anext__()  # first chunk, then the client stops reading
    await asyncio.sleep(0.5)
    done = eng._executor.submit(lambda: 1)  # another request wants the thread
    assert await asyncio.wait_for(asyncio.wrap_future(done), 4.0) == 1
    await agen.aclose()
    eng._executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_a_stalled_client_neither_pins_the_thread_nor_lets_the_model_run_ahead():
    """MS-092: one chunk per executor task. A client that stopped reading leaves the shared thread
    free at once (no bounded-queue wait on it) and the model does not compute chunks nobody asked for."""
    model = _Model(n=500)
    eng = _engine(model)
    agen = eng.synthesize_stream("hi")
    await agen.__anext__()
    await asyncio.sleep(0.5)
    assert model.computed <= 2, f"the model ran ahead of the client: {model.computed}"
    done = eng._executor.submit(lambda: 1)
    # a pinned thread would sit behind the 500-chunk stream and miss this deadline; completion is
    # the claim, not a stopwatch reading
    assert await asyncio.wait_for(asyncio.wrap_future(done), 4.0) == 1
    assert model.computed <= 2
    await agen.aclose()
    eng._executor.shutdown(wait=True)


class _SlowModel(_Model):
    def stream_generate(self, text, verbose=False):
        for _ in range(self.n):
            time.sleep(0.01)
            self.computed += 1
            yield SimpleNamespace(audio=np.zeros(16, dtype=np.float32), text="x")


@pytest.mark.asyncio
async def test_barge_in_stops_the_thread_while_the_consumer_is_not_reading():
    """The cancel event is set while the consumer is parked (a slow websocket send):
    the thread must stop at its next chunk, not run on until the queue fills."""
    model = _SlowModel(n=500)
    eng = _engine(model)
    ev = asyncio.Event()
    agen = eng.synthesize_stream("hi", cancel_event=ev)
    await agen.__anext__()  # first chunk, then the consumer parks
    ev.set()  # barge-in
    await asyncio.sleep(0.3)
    first = model.computed
    await asyncio.sleep(0.3)
    assert model.computed == first, "the thread kept computing after the cancel"
    assert first < 40
    await agen.aclose()
    eng._executor.shutdown(wait=True)


@pytest.mark.asyncio
async def test_a_stream_that_produces_no_audio_is_an_error_not_a_clean_end():
    eng = _engine(_Model(n=0))
    chunks = [c async for c in eng.synthesize_stream("hi")]
    assert (
        chunks and chunks[-1]["is_final"] and "no audio" in chunks[-1].get("error", "")
    )
