"""Transcription skips real silence only (peak under -60 dBFS over the whole clip), never quiet speech, and a digitally silent
upload for a known model that is not loaded yet is answered empty without loading it."""

from __future__ import annotations

import io
import wave
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine import audio_silence
from yunshu_gateway.main import create_app
from yunshu_gateway.routers import audio as A  # noqa: N812

SR = 16000


def _wav(x) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


def _speechlike(peak_dbfs: float, seconds=2.0):
    """Bursts of tone in a long near-silent clip: loud for one syllable, quiet elsewhere (the shape of real speech)."""
    n = int(SR * seconds)
    t = np.arange(n) / SR
    x = np.zeros(n)
    x[SR // 2 : SR // 2 + 3000] = np.sin(2 * np.pi * 220 * t[:3000])
    return x * 10 ** (peak_dbfs / 20)


@pytest.mark.parametrize(
    "peak_dbfs,silent",
    [
        (-3, False),
        (
            -42.4,
            False,
        ),  # the quietest of the 28 Cohere sample clips (en_us-1671); its RMS is -59.6 dBFS
        (-55, False),
        (-59, False),
        (-61, True),
        (-80, True),
    ],
)
def test_the_bound_is_the_peak_of_the_whole_clip(peak_dbfs, silent):
    x = _speechlike(peak_dbfs)
    assert audio_silence.is_silent_samples(x) is silent
    assert audio_silence.is_silent_bytes(_wav(x)) is silent


def test_digital_silence_and_dither_noise_are_silent_and_a_noisy_room_is_not():
    rng = np.random.default_rng(0)
    assert audio_silence.is_silent_samples(np.zeros(SR))
    assert audio_silence.is_silent_samples(np.array([]))
    assert audio_silence.is_silent_samples(rng.normal(0, 1e-5, SR))  # -100 dBFS dither
    assert not audio_silence.is_silent_samples(rng.normal(0, 3e-3, SR))  # room noise


def test_an_undecodable_upload_is_not_called_silent():
    assert audio_silence.is_silent_bytes(b"not audio at all" * 50) is False


class _Manager:
    """Knows the model, has not loaded it; loading it fails the test."""

    _entries = {"asr": object()}

    def get_entry(self, model):
        return self._entries.get(model)

    def resolve_model_id(self, model_id):
        return None if model_id == "nope" else model_id

    async def get_engine(self, model, *a, **k):
        if model not in self._entries:
            raise KeyError(model)
        raise AssertionError("a silent upload must not load the model")


@pytest.fixture
def client(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.setenv("YUNSHU_ALLOW_AUTO_LOAD", "1")
    monkeypatch.setattr(registry(), "model_manager", _Manager())
    monkeypatch.setattr(A, "_select_audio_engine", lambda _r, m, model, t: None)
    return TestClient(create_app())


def _post(client, blob, **data):
    return client.post(
        "/v1/audio/transcriptions",
        data={"model": "asr", **data},
        files={"file": ("a.wav", blob, "audio/wav")},
    )


def test_a_digitally_silent_upload_returns_empty_without_loading_the_model(client):
    r = _post(client, _wav(np.zeros(SR)))
    assert r.status_code == 200 and r.json()["text"] == ""
    r = _post(client, _wav(np.zeros(SR)), response_format="verbose_json", language="en")
    body = r.json()
    assert body["text"] == "" and body["language"] == "en" and body["segments"] == []
    assert _post(client, _wav(np.zeros(SR)), response_format="text").text == ""


def test_quiet_speech_still_goes_to_the_model(client):
    # the load is attempted (the manager refuses it here): the silent shortcut was not taken
    r = _post(client, _wav(_speechlike(-42)))
    assert r.status_code == 503  # the load failed, and says so (media routes, as chat)


def test_silence_for_an_unknown_model_keeps_the_error(client):
    r = client.post(
        "/v1/audio/transcriptions",
        data={"model": "nope"},
        files={"file": ("a.wav", _wav(np.zeros(SR)), "audio/wav")},
    )
    assert r.status_code == 404


def test_the_engine_transcribes_the_five_quiet_clip_shapes(tmp_path):
    """Peak -33 to -42 dBFS (the Cohere sample clips the old gate dropped) reaches the model; silence does not."""
    import asyncio
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from yunshu_engine import asr_engine

    for peak, expected in ((-42.4, True), (-33.3, True), (-70, False)):
        p = tmp_path / f"{peak}.wav"
        p.write_bytes(_wav(_speechlike(peak)))
        calls = []
        model = SimpleNamespace(
            generate=lambda path, calls=calls, **kw: (
                calls.append(1)
                or SimpleNamespace(
                    text="hi", language="en", segments=[], total_time=0.1
                )
            )
        )
        eng = asr_engine.ASREngine.__new__(asr_engine.ASREngine)
        eng._model, eng._vad = model, object()
        eng._executor = ThreadPoolExecutor(max_workers=1)
        eng._stats_lock = threading.Lock()
        eng._transcribe_count = 0
        eng._total_transcribe_ms = 0.0
        out = asyncio.run(eng.transcribe(str(p)))
        eng._executor.shutdown(wait=True)
        assert bool(calls) is expected and (out["text"] == "hi") is expected
