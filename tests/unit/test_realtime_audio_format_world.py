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


def _speak_at(monkeypatch, rate, **response):
    tts = ScriptedTTS(samples=960)
    tts.sample_rate = rate
    with realtime_world(ScriptedEngine("Hello there."), monkeypatch, tts=tts) as sock:
        sock.say("hi")
        return sum(
            map(len, _audio_bytes(sock.respond(modalities=["audio"], **response)))
        )


def test_a_48khz_tts_is_resampled_to_24khz_pcm16(monkeypatch):
    # 960 samples at 48 kHz are 20 ms = 480 samples at 24 kHz (one chunk off by a rate assumption is
    # 960 samples = 1920 bytes)
    assert abs(_speak_at(monkeypatch, 48000) - 960) <= 4


def test_a_48khz_tts_is_resampled_to_8khz_g711(monkeypatch):
    assert (
        abs(_speak_at(monkeypatch, 48000, output_audio_format="g711_ulaw") - 160) <= 2
    )


class _NonStreamTTS:
    """An engine with only ``synthesize`` (a full WAV), at a given rate."""

    is_loaded = True

    def __init__(self, rate):
        self.sample_rate = rate

    async def synthesize(self, text, voice=None):
        return b"\x01\x00" * 960


def test_a_non_streaming_48khz_tts_is_resampled_too(monkeypatch):
    with realtime_world(
        ScriptedEngine("Hello there."), monkeypatch, tts=_NonStreamTTS(48000)
    ) as sock:
        sock.say("hi")
        n = sum(map(len, _audio_bytes(sock.respond(modalities=["audio"]))))
    assert abs(n - 960) <= 4
