"""Non-stream TTS and ASR could not be cancelled: a client that disconnected still held the single MLX
thread until the whole synthesis / transcription finished. Both go through ModalityEngine._run_cancellable
now: a cancel stops synthesis at the next audio chunk, and drops either one before it starts when it is
still queued behind other work."""

from __future__ import annotations

import asyncio
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from yunshu_engine import asr_engine, tts_engine


class _TtsModel:
    sample_rate = 24000

    def __init__(self, n=200):
        self.n = n
        self.computed = 0
        self.first = threading.Event()

    def generate(self, text, verbose=False):
        for _ in range(self.n):
            self.computed += 1
            self.first.set()
            yield SimpleNamespace(audio=np.zeros(16, dtype=np.float32))


@pytest.fixture(autouse=True)
def _shutdown_executors(monkeypatch):
    """Every executor a test builds is shut down afterwards (no idle worker thread outlives the test)."""
    made = []

    class Tracked(ThreadPoolExecutor):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)

    monkeypatch.setattr(sys.modules[__name__], "ThreadPoolExecutor", Tracked)
    yield
    for ex in made:
        ex.shutdown(wait=False, cancel_futures=True)


def _tts(model):
    eng = tts_engine.TTSEngine.__new__(tts_engine.TTSEngine)
    eng._model = model
    eng._executor = ThreadPoolExecutor(max_workers=1)
    eng._stats_lock = threading.Lock()
    eng._synth_count = 0
    eng._total_synth_ms = 0.0
    return eng


@pytest.mark.asyncio
async def test_tts_cancel_event_stops_at_the_next_chunk():
    model = _TtsModel()
    eng = _tts(model)
    cancel = asyncio.Event()
    cancel.set()  # already cancelled: the model never starts
    with pytest.raises(asyncio.CancelledError):
        await eng.synthesize("hi", cancel_event=cancel)
    assert model.computed == 0


@pytest.mark.asyncio
async def test_tts_task_cancel_stops_a_running_synthesis():
    model = _TtsModel(n=10**7)
    eng = _tts(model)
    task = asyncio.ensure_future(eng.synthesize("hi"))
    await asyncio.get_running_loop().run_in_executor(None, model.first.wait, 5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    seen = model.computed
    await asyncio.sleep(0.2)
    # the worker thread stopped within a chunk or two of the cancel
    assert model.computed - seen <= 2
    assert model.computed < 10**6


@pytest.mark.asyncio
async def test_asr_cancelled_while_queued_never_runs_the_model(tmp_path):
    ran = []

    class _Model:
        def generate(self, path, **kw):
            ran.append(path)
            return SimpleNamespace(text="x", segments=[], language="en")

    eng = asr_engine.ASREngine.__new__(asr_engine.ASREngine)
    eng._model = _Model()
    eng._vad = None
    eng._executor = ThreadPoolExecutor(max_workers=1)
    eng._stats_lock = threading.Lock()
    eng._transcribe_count = 0
    eng._total_transcribe_ms = 0.0
    import wave

    wav = tmp_path / "a.wav"
    with wave.open(str(wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x01\x00" * 1600)
    gate = threading.Event()
    eng._executor.submit(gate.wait, 5)  # the thread is busy with other work
    cancel = asyncio.Event()
    task = asyncio.ensure_future(eng.transcribe(str(wav), cancel_event=cancel))
    await asyncio.sleep(0.05)
    cancel.set()
    await asyncio.sleep(0.1)
    gate.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert ran == []
