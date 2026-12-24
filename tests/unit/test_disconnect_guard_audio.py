"""A dropped client stops audio engine work: speech, speech/stream, transcriptions and translations.

Scripted TTS / ASR engines (subclasses, so the routes' isinstance selection takes them) run a slow call that
only ends on its ``cancel_event``; an ASGI client sends the request and then drops the connection."""

from __future__ import annotations

import asyncio
import io
import wave

import pytest

from tests.support.asgi_client import post_then_drop
from tests.support.wire_harness import install
from yunshu_engine.asr_engine import ASREngine
from yunshu_engine.tts_engine import TTSEngine


def _wav() -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(b"\x00\x00" * 1600)
    return buf.getvalue()


async def _wait(cancel_event, seen):
    seen["started"] = True
    try:
        # 10 s unless the cancel event is set or the task is cancelled
        for _ in range(200):
            if cancel_event is not None and cancel_event.is_set():
                seen["stopped"] = True
                return None
            await asyncio.sleep(0.05)
    except asyncio.CancelledError:
        seen["stopped"] = True
        raise
    seen["ran_to_completion"] = True


class SlowTTS(TTSEngine):
    def __init__(self, seen):
        self.seen = seen
        self.model_id = "m"
        self._model = (
            None  # no checkpoint: check_options and the speaker list take anything
        )

    sample_rate = 24000
    is_loaded = True

    async def synthesize(self, cancel_event=None, **_kw):
        await _wait(cancel_event, self.seen)
        raise RuntimeError("cancelled")

    def text_language(self, text, voice, language):
        return None

    async def prepare_language(self, *_a, **_kw):
        return None

    async def synthesize_stream(self, cancel_event=None, **_kw):
        await _wait(cancel_event, self.seen)
        return
        yield


class SlowASR(ASREngine):
    def __init__(self, seen):
        self.seen = seen
        self.model_id = "whisper-m"

    is_loaded = True

    async def transcribe(self, cancel_event=None, **_kw):
        await _wait(cancel_event, self.seen)
        raise RuntimeError("cancelled")


def _multipart(fields: dict, filename="a.wav"):
    boundary = "xxBOUNDARYxx"
    out = b""
    for k, v in fields.items():
        out += f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
    out += (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode()
        + _wav()
        + f"\r\n--{boundary}--\r\n".encode()
    )
    return out, f"multipart/form-data; boundary={boundary}".encode()


CASES = {
    "speech": (
        "/v1/audio/speech",
        "tts",
        {"model": "m", "input": "hello", "voice": "x"},
    ),
    "speech-stream": (
        "/v1/audio/speech/stream",
        "tts",
        {"model": "m", "input": "hello", "voice": "x"},
    ),
    "transcriptions": ("/v1/audio/transcriptions", "asr", None),
    "translations": ("/v1/audio/translations", "asr", None),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_dropped_client_stops_audio_engine(monkeypatch, name):
    from tests.support.gateway_registry import registry

    path, kind, body = CASES[name]
    seen: dict = {}
    client, _eng = install(monkeypatch)
    monkeypatch.setattr(
        registry(), "engine", SlowTTS(seen) if kind == "tts" else SlowASR(seen)
    )
    if body is None:
        raw, ctype = _multipart({"model": "whisper-m"})
        elapsed = asyncio.run(
            post_then_drop(client.app, path, None, raw=raw, content_type=ctype)
        )
    else:
        elapsed = asyncio.run(post_then_drop(client.app, path, body))
    assert seen.get("started"), f"{name}: the engine call was never reached"
    assert "ran_to_completion" not in seen, f"{name}: ran to completion after the drop"
    assert seen.get("stopped"), f"{name}: the engine never saw the cancel"
    assert elapsed < 5
