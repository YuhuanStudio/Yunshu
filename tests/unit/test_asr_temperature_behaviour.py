"""ASR temperature: unset means the model's own (Whisper fallback) decoding, an explicit value is honored.

Forcing a scalar 0.0 disabled Whisper's temperature-fallback schedule. The router passes None
when the field is absent and the engine drops a None before model.generate.
"""

from __future__ import annotations

import threading
import wave
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine import asr_engine
from yunshu_engine.asr_engine import ASREngine
from yunshu_engine.vad import EnergyVAD
from yunshu_gateway.main import create_app
from yunshu_gateway.routers import audio as A  # noqa: N812


class _Model:
    def __init__(self):
        self.kwargs: dict | None = None

    def generate(self, path, **kw):
        self.kwargs = kw
        return SimpleNamespace(text="hi", language="en", segments=[], total_time=0.1)


def _engine(model):
    eng = asr_engine.ASREngine.__new__(asr_engine.ASREngine)
    eng._model = model
    eng._vad = EnergyVAD()
    eng._executor = ThreadPoolExecutor(max_workers=1)
    eng._stats_lock = threading.Lock()
    eng._transcribe_count = 0
    eng._total_transcribe_ms = 0.0
    return eng


def _wav(path):
    pcm = np.full(16000, 0.5 * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(pcm.tobytes())


@pytest.mark.asyncio
@pytest.mark.parametrize("given,expect", [(None, "absent"), (0.3, 0.3), (0.0, 0.0)])
async def test_engine_passes_only_an_explicit_temperature(tmp_path, given, expect):
    p = tmp_path / "a.wav"
    _wav(p)
    model = _Model()
    eng = _engine(model)
    await eng.transcribe(str(p), temperature=given)
    eng._executor.shutdown(wait=True)
    assert model.kwargs is not None
    if expect == "absent":
        assert "temperature" not in model.kwargs
    else:
        assert model.kwargs["temperature"] == expect


class _Spy(ASREngine):
    def __init__(self):
        self.seen: dict | None = None

    model_name = "asr"
    is_loaded = True

    async def transcribe(self, **kw):
        self.seen = kw
        return {"text": "hello", "language": "en"}


@pytest.fixture
def spy_client(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(registry(), "model_manager", None)
    eng = _Spy()
    monkeypatch.setattr(A, "_select_audio_engine", lambda _r, m, model, t: eng)
    return TestClient(create_app()), eng


def _post(client, **data):
    return client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", **data},
        files={"file": ("a.wav", b"RIFF....", "audio/wav")},
    )


def test_route_leaves_temperature_unset_by_default(spy_client):
    client, eng = spy_client
    assert _post(client).status_code == 200
    assert eng.seen is not None and eng.seen["temperature"] is None


def test_route_forwards_an_explicit_temperature(spy_client):
    client, eng = spy_client
    assert _post(client, temperature="0.4").status_code == 200
    assert eng.seen is not None and eng.seen["temperature"] == 0.4


@pytest.mark.asyncio
async def test_engine_forwards_a_request_seed_and_drops_an_unset_one(tmp_path):
    """None temperature still means the model's fallback schedule; its sampling is seeded: the request seed when given, else
    the family's fixed default (the engine passes nothing)."""
    p = tmp_path / "a.wav"
    _wav(p)
    for given, present in ((None, False), (7, True), (0, True)):
        model = _Model()
        eng = _engine(model)
        await eng.transcribe(str(p), seed=given)
        eng._executor.shutdown(wait=True)
        assert model.kwargs is not None
        assert "temperature" not in model.kwargs
        assert ("seed" in model.kwargs) is present
        if present:
            assert model.kwargs["seed"] == given


def test_route_forwards_the_seed(spy_client):
    client, eng = spy_client
    assert _post(client, seed="42").status_code == 200
    assert eng.seen is not None and eng.seen["seed"] == 42
    assert eng.seen["temperature"] is None
    assert _post(client).status_code == 200 and eng.seen["seed"] is None
