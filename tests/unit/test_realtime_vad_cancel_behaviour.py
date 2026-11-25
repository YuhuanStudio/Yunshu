"""server_vad measures the silence window in audio time, and response.cancel with nothing running answers an
error. Both run the session code (the VAD chunk handler, the WebSocket route) instead of reading its source."""

from __future__ import annotations

import asyncio
import struct

from tests.support.gateway_registry import registry
from tests.support.realtime_world import ScriptedEngine, realtime_world
from yunshu_gateway.realtime import session as rt
from yunshu_gateway.realtime.events import RealtimeEvent
from yunshu_gateway.realtime.session_config import SessionConfig

SPEECH = struct.pack("<2400h", *([10000] * 2400))  # 100 ms at 24 kHz pcm16
SILENCE = b"\x00" * 4800  # 100 ms


def _session():
    s = rt.RealtimeSession.__new__(rt.RealtimeSession)
    s.registry = registry()
    s.session = SessionConfig()  # server_vad, silence_duration_ms 500
    s._audio_buffer = bytearray()
    s._audio_origin = 0
    s._vad_speaking = False
    s._vad_silence_bytes = 0
    s._vad_speech_start_offset = 0
    s._active_response = None
    s._events = []

    async def _send(ev):
        s._events.append(ev)

    s.send_event = _send

    async def _noop(*_a, **_k):
        return None

    s._auto_commit_and_respond = _noop
    return s


def _stopped(s):
    return [
        e
        for e in s._events
        if e.get("type") == RealtimeEvent.INPUT_AUDIO_BUFFER_SPEECH_STOPPED
    ]


async def _feed(s, chunk):
    s._audio_buffer.extend(chunk)
    await s._run_vad(chunk)


def test_silence_window_counts_audio_bytes_however_fast_the_chunks_arrive():
    s = _session()

    async def run():
        await _feed(s, SPEECH)
        for _ in range(4):  # 400 ms of silence, delivered back to back (a bulk upload)
            await _feed(s, SILENCE)
        before = len(_stopped(s))
        await _feed(s, SILENCE)  # the 500 ms mark
        return before

    before = asyncio.run(run())
    assert before == 0
    assert len(_stopped(s)) == 1


def test_silence_window_ignores_wall_clock_delivery_gaps(monkeypatch):
    s = _session()
    clock = iter(
        range(0, 10_000, 30)
    )  # every monotonic() read is 30 s later than the last
    monkeypatch.setattr(rt.time, "monotonic", lambda: next(clock))

    async def run():
        await _feed(s, SPEECH)
        for _ in range(4):
            await _feed(s, SILENCE)

    asyncio.run(run())
    assert _stopped(s) == []  # 30 s of wall clock, but only 400 ms of audio silence


def test_response_cancel_with_nothing_running_answers_an_error(monkeypatch):
    with realtime_world(ScriptedEngine(), monkeypatch) as sock:
        sock.send({"type": "response.cancel"})
        sock.send(
            {"type": "session.update", "session": {"instructions": "x"}}
        )  # sentinel: ends the read
        got = sock.until("session.updated")
    errors = [e for e in got if e["type"] == "error"]
    assert (
        len(errors) == 1 and errors[0]["error"]["code"] == "response_cancel_not_active"
    )
    assert (
        got.index(errors[0]) < len(got) - 1
    )  # answered before the sentinel, not silently dropped
