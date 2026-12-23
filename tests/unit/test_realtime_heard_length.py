"""After a barge-in the conversation keeps what was heard: the reply's duration is the audio that
was actually sent, not a fixed rate per character (Mandarin takes about three times as long)."""

from __future__ import annotations

import pytest

from tests.support.realtime_audio_support import _make_session

TEXT = (
    "今天台北天氣晴朗，氣溫大約二十五度，下午可能有短暫陣雨，出門記得帶傘，晚上會轉涼。"
)
PCM_MS = 48  # bytes per ms of pcm16 at 24 kHz


async def _truncated(session, item_id, at_ms):
    await session._handle_conversation_item_truncate(
        {"item_id": item_id, "audio_end_ms": at_ms}
    )
    item = next(i for i in session.conversation.items if i.item_id == item_id)
    return item.content[0]["transcript"]


@pytest.mark.asyncio
async def test_the_duration_is_the_audio_sent():
    s = _make_session()
    seconds = len(TEXT) * 0.22
    s._resp_audio_bytes = int(seconds * 1000) * PCM_MS
    assert s._spoken_ms(TEXT, complete=True) == int(seconds * 1000)


@pytest.mark.asyncio
async def test_g711_bytes_are_counted_at_their_rate():
    s = _make_session()
    s._resp_audio_bytes = 8 * 4000
    s._resp_fmt = "g711_ulaw"
    assert s._spoken_ms("hello", complete=True) == 4000


@pytest.mark.asyncio
async def test_interrupted_reply_is_not_taken_as_heard_in_full():
    s = _make_session()
    s._partial_text = TEXT
    # synthesis was cut: only 5 s of audio went out for the whole text
    s._resp_audio_bytes = 5000 * PCM_MS
    await s._keep_interrupted_item("item_a", True)
    kept = await _truncated(s, "item_a", 5000)
    assert 0 < len(kept) < len(TEXT) * 0.7


@pytest.mark.asyncio
async def test_without_audio_counted_chinese_is_estimated_at_its_own_rate():
    s = _make_session()
    assert s._spoken_ms("天" * 10, complete=True) == 2200
    assert s._spoken_ms("a" * 10, complete=True) == 700
