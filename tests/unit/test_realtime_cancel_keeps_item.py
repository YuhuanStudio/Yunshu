"""response.cancel / barge-in keeps the interrupted reply as an incomplete assistant item.

The item used to be added to the conversation only on the happy path, so the
conversation.item.truncate a client sends after a barge-in answered "Item not found" and
the next turn's prompt forgot the reply the user had just heard part of.
"""

from __future__ import annotations

import asyncio

import pytest

from tests.support.engine_outputs import engine_out
from tests.support.realtime_audio_support import _make_session
from yunshu_gateway.realtime.conversation import ConversationItem


@pytest.fixture(autouse=True)
def _a_speech_model_is_loaded(monkeypatch):
    """These sessions speak through a stand-in; without a loaded speech model a session answers in text."""
    monkeypatch.setattr(
        "yunshu_gateway.realtime.session.RealtimeSession._voice_available",
        lambda self: True,
    )


class _SlowLLM:
    """Streams two tokens, then waits (the consumer is cancelled while it waits)."""

    async def generate_stream(self, **kw):
        yield engine_out(new_text="Hello there, ", finish_reason=None, error=None)
        yield engine_out(new_text="friend", finish_reason=None, error=None)
        await asyncio.sleep(30)
        yield engine_out(new_text="!", finish_reason="stop", error=None)


def _types(session):
    return [e["type"] for e in session.ws.sent]


async def _interrupt(modalities):
    s = _make_session()
    s._initial_engine = _SlowLLM()
    s._initial_model = s.session.model
    s.session.modalities = modalities
    s.conversation.add_item(
        ConversationItem(
            "item_user",
            "message",
            role="user",
            content=[{"type": "input_text", "text": "hi"}],
        )
    )
    await s._handle_response_create({})
    for _ in range(200):  # let the stream reach the slow wait
        await asyncio.sleep(0.01)
        if sum(".delta" in t for t in _types(s)) >= 2:
            break
    item_id = s._active_response._item_id
    await s._handle_response_cancel({})
    return s, item_id


@pytest.mark.asyncio
async def test_cancel_keeps_partial_text_item_and_truncate_finds_it():
    s, item_id = await _interrupt(["text"])
    item = next(it for it in s.conversation.items if it.item_id == item_id)
    assert item.role == "assistant" and item.status == "incomplete"
    assert item.content[0]["text"] == "Hello there, friend"
    assert "conversation.item.created" in _types(s)
    # the closing output_item.done carries the text and the incomplete status
    done = [e for e in s.ws.sent if e["type"] == "response.output_item.done"][-1]
    assert done["item"]["status"] == "incomplete"
    # the model remembers the interrupted reply
    assert any("Hello there, friend" in str(m) for m in s._build_messages())
    s.ws.sent.clear()
    await s._handle_conversation_item_truncate({"item_id": item_id, "audio_end_ms": 10})
    assert "error" not in _types(s)


@pytest.mark.asyncio
async def test_cancel_audio_response_keeps_audio_part_with_transcript():
    s, item_id = await _interrupt(["audio", "text"])
    item = next(it for it in s.conversation.items if it.item_id == item_id)
    part = item.content[0]
    assert part["type"] == "audio" and part["transcript"] == "Hello there, friend"
    assert part["duration_ms"] > 0
    s.ws.sent.clear()
    await s._handle_conversation_item_truncate({"item_id": item_id, "audio_end_ms": 10})
    assert "error" not in _types(s)


class _ToolLLM:
    async def generate_stream(self, **kw):
        yield engine_out(new_text="Checking. ", finish_reason=None, error=None)
        yield engine_out(
            new_text='<tool_call>{"name": "get_w", "arguments": {}}</tool_call>',
            finish_reason="stop",
            error=None,
        )


@pytest.mark.asyncio
async def test_a_barge_in_during_speech_leaves_no_call_the_client_never_got(
    monkeypatch,
):
    s = _make_session()
    s._initial_engine = _ToolLLM()
    s._initial_model = s.session.model
    s.session.modalities = ["audio", "text"]
    s.session.tools = [{"type": "function", "name": "get_w", "parameters": {}}]
    speaking = asyncio.Event()

    async def speak(*a, **kw):
        speaking.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(s, "_synthesize_audio_response", speak)
    s.conversation.add_item(
        ConversationItem(
            "item_user",
            "message",
            role="user",
            content=[{"type": "input_text", "text": "hi"}],
        )
    )
    await s._handle_response_create({})
    await asyncio.wait_for(speaking.wait(), 5)
    # the client has the call before any audio has to be produced
    assert "response.function_call_arguments.done" in _types(s)
    await s._handle_response_cancel({})
    calls = [i for i in s.conversation.items if i.item_type == "function_call"]
    sent = [
        e for e in s.ws.sent if e["type"] == "response.function_call_arguments.done"
    ]
    assert [c.call_id for c in calls] == [e["call_id"] for e in sent]
    messages = s._build_messages()
    assert messages[-1]["role"] == "assistant" and messages[-1]["tool_calls"]
    assert "Checking." in messages[-1]["content"]


@pytest.mark.asyncio
@pytest.mark.parametrize("ending", ["interrupted", "spoken"])
async def test_a_result_sent_back_at_once_follows_its_call(monkeypatch, ending):
    """The client may answer as soon as it has the call, while the reply is still being spoken."""
    s = _make_session()
    s._initial_engine = _ToolLLM()
    s._initial_model = s.session.model
    s.session.modalities = ["audio", "text"]
    s.session.tools = [{"type": "function", "name": "get_w", "parameters": {}}]
    speaking, finish = asyncio.Event(), asyncio.Event()

    async def speak(*a, **kw):
        speaking.set()
        await finish.wait()

    monkeypatch.setattr(s, "_synthesize_audio_response", speak)
    s.conversation.add_item(
        ConversationItem(
            "item_user",
            "message",
            role="user",
            content=[{"type": "input_text", "text": "hi"}],
        )
    )
    await s._handle_response_create({})
    await asyncio.wait_for(speaking.wait(), 5)
    call = next(
        e for e in s.ws.sent if e["type"] == "response.function_call_arguments.done"
    )
    await s._handle_conversation_item_create(
        {
            "item": {
                "type": "function_call_output",
                "call_id": call["call_id"],
                "output": "sunny",
            }
        }
    )
    if ending == "interrupted":
        await s._handle_response_cancel({})
    else:
        finish.set()
        await s._active_response
    messages = s._build_messages()
    assert [m["role"] for m in messages] == ["user", "assistant", "tool"]
    assert messages[1]["tool_calls"][0]["id"] == call["call_id"]
    assert "Checking." in messages[1]["content"]
    reply = next(i for i in s.conversation.items if i.role == "assistant")
    assert reply.status == ("incomplete" if ending == "interrupted" else "completed")
    assert _types(s).count("conversation.item.created") >= 1


@pytest.mark.asyncio
async def test_a_cancel_after_a_truncate_keeps_the_truncated_text(monkeypatch):
    s = _make_session()
    s._initial_engine = _ToolLLM()
    s._initial_model = s.session.model
    s.session.modalities = ["audio", "text"]
    s.session.tools = [{"type": "function", "name": "get_w", "parameters": {}}]
    speaking = asyncio.Event()

    async def speak(*a, **kw):
        speaking.set()
        await asyncio.sleep(30)

    monkeypatch.setattr(s, "_synthesize_audio_response", speak)
    s.conversation.add_item(
        ConversationItem(
            "item_user",
            "message",
            role="user",
            content=[{"type": "input_text", "text": "hi"}],
        )
    )
    await s._handle_response_create({})
    await asyncio.wait_for(speaking.wait(), 5)
    item_id = s._active_response._item_id
    await s._handle_conversation_item_truncate(
        {"item_id": item_id, "audio_end_ms": 100}
    )
    await s._handle_response_cancel({})
    item = s.conversation.get_item(item_id)
    assert item.status == "incomplete"
    assert len(item.content[0]["transcript"]) < len("Checking.")
