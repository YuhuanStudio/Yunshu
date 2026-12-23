"""With several audio models loaded, the request's `model` picks the engine (not the first of its type).

Driven through the real routes: /v1/audio/transcriptions (two ASR engines) and /v1/audio/speech/stream
(two TTS engines whose sample rates differ, so a wrong pick is visible in the stream header).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine.asr_engine import ASREngine
from yunshu_engine.tts_engine import TTSEngine
from yunshu_gateway.main import create_app


def _entry(model_id, engine):
    return SimpleNamespace(model_id=model_id, engine=engine, is_loaded=True)


@pytest.fixture
def client_for(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)

    def make(*entries):
        monkeypatch.setattr(
            registry(),
            "model_manager",
            SimpleNamespace(list_entries=lambda: list(entries)),
        )
        return TestClient(create_app())

    return make


class _ASR(ASREngine):
    def __init__(self, tag):
        self.tag = tag

    model_name = "asr"
    is_loaded = True

    async def transcribe(self, **kw):
        return {"text": f"from-{self.tag}", "language": "en"}


def test_transcription_is_served_by_the_requested_asr_model(client_for):
    client = client_for(
        _entry("whisper", _ASR("whisper")), _entry("qwen3-asr", _ASR("qwen3-asr"))
    )
    for model in ("qwen3-asr", "whisper"):
        r = client.post(
            "/v1/audio/transcriptions",
            data={"model": model},
            files={"file": ("a.wav", b"RIFF....", "audio/wav")},
        )
        assert r.status_code == 200, r.text
        assert r.json()["text"] == f"from-{model}"


class _TTSModel:
    def __init__(self, sample_rate):
        self.sample_rate = sample_rate

    def generate(self, text, verbose=False, **kw):
        yield SimpleNamespace(audio=np.full(480, 0.1, dtype=np.float32), text=text)


def _tts(rate):
    eng = TTSEngine("/models/test-tts")
    eng._model = _TTSModel(rate)
    eng._running = True
    return eng


def test_stream_speech_is_served_by_the_requested_tts_model(client_for):
    client = client_for(_entry("kokoro", _tts(24000)), _entry("dia", _tts(16000)))
    for model, rate in (("dia", 16000), ("kokoro", 24000)):
        r = client.post(
            "/v1/audio/speech/stream",
            json={"model": model, "input": "hello", "voice": "alloy"},
        )
        assert r.status_code == 200, r.text
        events = [
            json.loads(ln[6:])
            for ln in r.text.splitlines()
            if ln.startswith("data: ") and ln != "data: [DONE]"
        ]
        header = next(e for e in events if e["type"] == "header")
        assert header["sample_rate"] == rate, model


def test_stream_kokoro_missing_resource_returns_503(client_for, monkeypatch):
    from yunshu_engine import kokoro_spacy

    class Kokoro(_TTSModel):
        __module__ = "mlx_audio.tts.models.kokoro.kokoro"

    engine = _tts(24000)
    engine._model = Kokoro(24000)

    def offline():
        raise ImportError("offline; install with uv pip install model")

    monkeypatch.setattr(kokoro_spacy, "ensure_english_model", offline)
    client = client_for(_entry("kokoro", engine))
    response = client.post(
        "/v1/audio/speech/stream",
        json={"model": "kokoro", "input": "hello", "voice": "alloy"},
    )
    assert response.status_code == 503
    assert "offline" in response.text and "uv pip install" in response.text


@pytest.mark.parametrize("path", ["/v1/audio/speech", "/v1/audio/speech/stream"])
def test_registered_unloaded_tts_loads(monkeypatch, path):
    eng = _tts(24000)
    entry = SimpleNamespace(model_id="new", engine=None, is_loaded=False)

    async def get_engine(model):
        assert model == "new"
        return eng

    manager = SimpleNamespace(
        list_entries=lambda: [entry],
        get_entry=lambda model: entry,
        get_engine=get_engine,
    )
    monkeypatch.setattr(registry(), "engine", None)
    monkeypatch.setattr(registry(), "model_manager", manager)
    response = TestClient(create_app()).post(
        path,
        json={
            "model": "new",
            "input": "hello",
            "voice": "alloy",
            "response_format": "wav",
        },
    )
    assert response.status_code == 200, response.text


def test_realtime_new_voices_are_mapped():
    from yunshu_engine.omni_engine import voice_alias_names
    from yunshu_gateway.realtime.session_config import _is_valid_realtime_voice

    for voice in ("marin", "cedar"):
        assert _is_valid_realtime_voice(voice)
        assert voice in voice_alias_names()
        assert voice in TTSEngine.OPENAI_VOICE_ALIASES
