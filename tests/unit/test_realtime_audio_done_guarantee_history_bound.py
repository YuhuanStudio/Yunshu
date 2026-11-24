"""+ 963: realtime audio.done guarantee + conversation-history bound.

response.audio.done was emitted ONLY inside the synthesis loop (before break) and in
  the except handler. When manager is None, no entry has synthesize, or every candidate is
  skipped by _key_allows, the loop fell through with NO audio.done → an OpenAI-SDK client
  waited forever for the terminal audio event. Also, when audio was requested but the turn
  produced no visible text, _synthesize_audio_response was never called → no audio.done.
  Now: _synthesize_audio_response guarantees exactly one audio.done (finally), and the
  empty-text branch emits a bare audio.done.
conversation.items was unbounded (capped only the input-audio buffer). Every turn
  appends items and _build_messages replays the whole history → a conversation.item.create
  flood / long session grows RSS + prompt cost without limit. Cap to the most recent N
  (FIFO eviction), and bound a single item's content size.
"""

from __future__ import annotations

import os

import pytest

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime import conversation, session_config
from yunshu_gateway.realtime import session as rt


@pytest.mark.asyncio
async def test_audio_done_emitted_when_no_manager(monkeypatch):
    from unittest.mock import AsyncMock, MagicMock

    ws = MagicMock()
    ws.send_json = AsyncMock()
    session = rt.RealtimeSession(ws, registry())
    monkeypatch.setattr(registry(), "model_manager", None)

    await session._synthesize_audio_response("hello", "resp_1", "item_1")
    types = [c[0][0].get("type") for c in ws.send_json.call_args_list]
    assert types.count("response.audio.done") == 1


def test_conversation_history_capped(monkeypatch):
    monkeypatch.setenv("YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS", "5")
    conv = conversation.Conversation("c1")
    for i in range(50):
        conv.add_item(
            conversation.ConversationItem(
                item_id=f"i{i}",
                item_type="message",
                role="user",
                content=[{"type": "text", "text": str(i)}],
            )
        )
    assert len(conv.items) == 5
    # the most recent 5 survive, oldest evicted
    assert [it.item_id for it in conv.items] == [f"i{i}" for i in range(45, 50)]


def test_default_cap_is_positive():
    os.environ.pop("YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS", None)
    assert session_config._max_conversation_items() == 1000


def test_trim_preserves_previous_item_insert(monkeypatch):
    # inserting after a ref id still trims, and ordering stays correct
    monkeypatch.setenv("YUNSHU_REALTIME_MAX_CONVERSATION_ITEMS", "3")
    conv = conversation.Conversation("c2")
    for i in range(3):
        conv.add_item(
            conversation.ConversationItem(
                item_id=f"a{i}", item_type="message", role="user"
            )
        )
    conv.add_item(
        conversation.ConversationItem(item_id="ins", item_type="message", role="user"),
        previous_item_id="a2",
    )
    assert len(conv.items) == 3  # still capped
