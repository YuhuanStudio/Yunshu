"""conversation.item.retrieve -> conversation.item.retrieved (OpenAI Realtime), in both dialects,
and the input transcription ``.delta`` that precedes ``.completed``."""

from __future__ import annotations

import pytest

from tests.support.realtime_audio_support import _make_session


async def _create(s, item_id="it1"):
    await s._handle_event(
        {
            "type": "conversation.item.create",
            "item": {
                "id": item_id,
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "hello"}],
            },
        }
    )
    s.ws.sent.clear()


@pytest.mark.asyncio
async def test_retrieve_returns_the_stored_item():
    s = _make_session()
    await _create(s)
    await s._handle_event({"type": "conversation.item.retrieve", "item_id": "it1"})
    (ev,) = s.ws.sent
    assert ev["type"] == "conversation.item.retrieved"
    assert ev["item"]["id"] == "it1" and ev["item"]["role"] == "user"
    assert "hello" in str(ev["item"]["content"])


@pytest.mark.asyncio
async def test_retrieve_unknown_and_missing_ids_are_errors():
    s = _make_session()
    await s._handle_event({"type": "conversation.item.retrieve", "item_id": "nope"})
    await s._handle_event({"type": "conversation.item.retrieve"})
    errs = [e["error"] for e in s.ws.sent]
    assert [e["type"] for e in s.ws.sent] == ["error", "error"]
    assert errs[0]["code"] == "item_not_found" and errs[1]["param"] == "item_id"


@pytest.mark.asyncio
async def test_retrieved_item_is_ga_shaped_on_the_ga_dialect():
    from yunshu_gateway.realtime import wire_ga

    out = wire_ga.to_ga(
        {
            "type": "conversation.item.retrieved",
            "item": {
                "id": "a",
                "type": "message",
                "role": "assistant",
                "content": [{"type": "text", "text": "x"}],
            },
        }
    )
    assert out[0]["type"] == "conversation.item.retrieved"
    assert out[0]["item"]["content"][0]["type"] == "output_text"
    assert out[0]["item"]["object"] == "realtime.item"


@pytest.mark.asyncio
async def test_transcription_sends_delta_then_completed():
    s = _make_session()
    await s._send_transcription("it9", "words")
    assert [e["type"] for e in s.ws.sent] == [
        "conversation.item.input_audio_transcription.delta",
        "conversation.item.input_audio_transcription.completed",
    ]
    assert s.ws.sent[0]["delta"] == "words" and s.ws.sent[1]["transcript"] == "words"


@pytest.mark.asyncio
async def test_session_speed_is_validated_echoed_and_reaches_tts():
    from yunshu_gateway.realtime import wire_ga

    s = _make_session()
    ev = wire_ga.from_ga(
        {"type": "session.update", "session": {"audio": {"output": {"speed": 1.25}}}}
    )
    await s._handle_event(ev)
    assert s.session.speed == 1.25
    assert (
        wire_ga.to_ga(s.ws.sent[-1])[0]["session"]["audio"]["output"]["speed"] == 1.25
    )
    s.ws.sent.clear()
    await s._handle_event({"type": "session.update", "session": {"speed": 9}})
    assert (
        s.ws.sent[0]["type"] == "error"
        and s.ws.sent[0]["error"]["param"] == "session.speed"
    )
    assert s.session.speed == 1.25
