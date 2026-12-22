"""WebRTC plays audio from a buffer after the reply is done: ``output_audio_buffer.stopped`` comes
when it has drained, and until then a barge-in or a clear empties it."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime.session import RealtimeSession
from yunshu_gateway.realtime.webrtc import ChannelSocket


class _Track:
    def __init__(self):
        self.buffer = bytearray()
        self.moved = asyncio.Event()

    async def append(self, pcm):
        self.buffer.extend(pcm)

    def clear(self):
        self.buffer.clear()
        self.moved.set()

    async def drained(self):
        while self.buffer:
            self.moved.clear()
            await self.moved.wait()


def _session():
    sent: list[dict] = []
    channel = SimpleNamespace(
        bufferedAmount=0, send=lambda d: sent.append(json.loads(d))
    )
    track = _Track()
    socket = ChannelSocket(channel, track)
    s = RealtimeSession(socket, registry(), dialect="ga")
    return s, track, lambda: [e["type"] for e in sent]


async def _speak(s):
    await s.send_event(
        {"type": "response.created", "response": {"id": "r1", "modalities": ["audio"]}}
    )
    await s.send_event(
        {"type": "response.audio.delta", "response_id": "r1", "delta": "AAAA" * 320}
    )
    await s.send_event({"type": "response.audio.done", "response_id": "r1"})


@pytest.mark.asyncio
async def test_stopped_waits_until_the_audio_has_played():
    s, track, types = _session()
    await _speak(s)
    await asyncio.sleep(0.02)
    assert "output_audio_buffer.stopped" not in types()
    track.clear()  # the peer played the last frame
    await asyncio.sleep(0.02)
    assert types().count("output_audio_buffer.stopped") == 1


@pytest.mark.asyncio
async def test_clear_cuts_the_tail_of_a_finished_reply():
    s, track, types = _session()
    await _speak(s)
    await s._handle_output_audio_buffer_clear({})
    await asyncio.sleep(0.02)
    assert not track.buffer
    assert types().count("output_audio_buffer.cleared") == 1
    assert "output_audio_buffer.stopped" not in types()


@pytest.mark.asyncio
async def test_speaking_over_the_tail_cuts_it():
    s, track, types = _session()
    s.session.turn_detection = {"type": "server_vad", "threshold": 0.5}
    await _speak(s)
    loud = b"\xff\x3f" * 4800  # 200 ms
    s._audio_buffer.extend(loud)
    await s._run_vad(loud)
    assert not track.buffer and "output_audio_buffer.cleared" in types()


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["clear", "speech"])
async def test_cutting_while_the_next_reply_is_silent_stops_the_earlier_one(how):
    s, track, types = _session()
    await _speak(s)
    running = asyncio.create_task(asyncio.sleep(30))  # the next reply, no audio yet
    s._active_response = running

    async def cancel(event):
        running.cancel()

    s._handle_response_cancel = cancel
    if how == "clear":
        await s._handle_output_audio_buffer_clear({})
    else:
        s.session.turn_detection = {"type": "server_vad", "threshold": 0.5}
        loud = b"\xff\x3f" * 4800
        s._audio_buffer.extend(loud)
        await s._run_vad(loud)
    await asyncio.sleep(0)
    assert not track.buffer and "output_audio_buffer.cleared" in types()
    assert running.cancelled()
