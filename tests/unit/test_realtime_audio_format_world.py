"""Per-response output_audio_format through the real Realtime route: response.create carries a format that wins
over the session default for that one response (a pcm16 session asked for g711_ulaw once got 24 kHz pcm16)."""

from __future__ import annotations

import base64

from tests.support.realtime_world import ScriptedEngine, ScriptedTTS, realtime_world


def _audio_bytes(events):
    return [
        base64.b64decode(e["delta"])
        for e in events
        if e["type"] == "response.output_audio.delta"
    ]


def _speak(monkeypatch, **response):
    tts = ScriptedTTS(samples=960)  # 40 ms of 24 kHz pcm16 = 1920 bytes
    with realtime_world(ScriptedEngine("Hello there."), monkeypatch, tts=tts) as sock:
        sock.say("hi")
        return _audio_bytes(sock.respond(modalities=["audio"], **response))


def test_per_response_g711_is_encoded_at_8khz_one_byte_per_sample(monkeypatch):
    chunks = _speak(monkeypatch, output_audio_format="g711_ulaw")
    assert sum(map(len, chunks)) == 320  # 960 samples / 3 (24 -> 8 kHz) at 1 byte
    assert all(len(c) <= 160 for c in chunks)


def test_no_override_uses_the_session_pcm16(monkeypatch):
    chunks = _speak(monkeypatch)
    assert sum(map(len, chunks)) == 1920


def test_invalid_per_response_format_falls_back_to_the_session_format(monkeypatch):
    assert sum(map(len, _speak(monkeypatch, output_audio_format="mp3-ish"))) == 1920


def test_per_response_format_does_not_stick_to_the_session(monkeypatch):
    tts = ScriptedTTS(samples=960)
    with realtime_world(ScriptedEngine("Hello there."), monkeypatch, tts=tts) as sock:
        sock.say("hi")
        first = _audio_bytes(
            sock.respond(modalities=["audio"], output_audio_format="g711_alaw")
        )
        second = _audio_bytes(sock.respond(modalities=["audio"]))
    assert sum(map(len, first)) == 320 and sum(map(len, second)) == 1920
