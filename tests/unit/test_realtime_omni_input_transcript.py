"""Native-omni realtime: a committed audio turn is an audio item, and the Thinker's transcript of it arrives as
conversation.item.input_audio_transcription.completed when the session asked for input transcription (OpenAI: opt-in)."""

from __future__ import annotations

import asyncio
import struct
from unittest.mock import AsyncMock, MagicMock

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime import session as rt
from yunshu_gateway.routers import omni as omni_router


class _FakeOmni:
    def __init__(self, text="the secret word is pineapple", fail=False):
        self.text, self.fail, self.paths = text, fail, []

    async def transcribe(self, path, **kw):
        self.paths.append(path)
        if self.fail:
            raise RuntimeError("boom")
        return self.text


def _session():
    ws = MagicMock()
    ws.send_json = AsyncMock()
    s = rt.RealtimeSession(ws, registry())
    sent: list[dict] = []

    async def send(event):
        sent.append(event)

    s.send_event = send
    return s, sent


def _pcm(ms=100):
    n = int(24000 * ms / 1000)
    return struct.pack(f"<{n}h", *([1000] * n))


def _drain(s):
    async def go():
        for t in list(s.__dict__.get("_lane_tasks", ())):
            await t

    return go()


def test_the_audio_turn_is_an_item_without_a_transcript_when_transcription_is_off(
    monkeypatch,
):
    fake = _FakeOmni()
    monkeypatch.setattr(omni_router, "_get_omni_engine", lambda _r: fake)

    async def run():
        s, sent = _session()
        await s._announce_omni_user_audio("item_a", None, _pcm())
        await _drain(s)
        return s, sent

    s, sent = asyncio.run(run())
    assert [e["type"] for e in sent] == ["conversation.item.created"]
    assert sent[0]["item"]["content"][0]["type"] == "input_audio"
    assert (
        fake.paths == []
    )  # nothing transcribed: OpenAI makes input transcription opt-in
    assert s.conversation.items[-1].item_id == "item_a"


def test_a_configured_session_gets_the_thinkers_transcript_and_history_carries_it(
    monkeypatch,
):
    fake = _FakeOmni()
    monkeypatch.setattr(omni_router, "_get_omni_engine", lambda _r: fake)

    async def run():
        s, sent = _session()
        s.session.input_audio_transcription = {"model": "gpt-4o-transcribe"}
        await s._announce_omni_user_audio("item_b", "item_prev", _pcm())
        await _drain(s)
        return s, sent

    s, sent = asyncio.run(run())
    types = [e["type"] for e in sent]
    assert types == [
        "conversation.item.created",
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.completed",
    ]
    done = sent[2]
    assert done["item_id"] == "item_b" and done["content_index"] == 0
    assert done["transcript"] == "the secret word is pineapple"
    assert len(fake.paths) == 1
    # the next turn's history reads the words
    msgs = s._build_messages()
    assert {"role": "user", "content": "the secret word is pineapple"} in msgs


def test_a_failed_transcript_is_an_event_and_never_ends_the_session(monkeypatch):
    monkeypatch.setattr(
        omni_router, "_get_omni_engine", lambda _r: _FakeOmni(fail=True)
    )

    async def run():
        s, sent = _session()
        s.session.input_audio_transcription = {"model": "x"}
        await s._announce_omni_user_audio("item_c", None, _pcm())
        await _drain(s)
        return sent

    sent = asyncio.run(run())
    assert sent[-1]["type"] == "conversation.item.input_audio_transcription.failed"
    assert sent[-1]["item_id"] == "item_c"
