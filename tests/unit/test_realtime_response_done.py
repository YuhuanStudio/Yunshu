"""the two early-error returns in RealtimeSession._generate_response
(empty conversation / no engine) emitted only an `error` event and returned. In
the OpenAI Realtime protocol an `error` does NOT terminate a response — it stays
in_progress until `response.done` — so the client's response future hung forever
(and the SDK refused the next turn). Both paths must emit a terminal response.done."""

from __future__ import annotations

import asyncio

import pytest

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime.session import RealtimeSession


def _session_capturing(events):
    s = RealtimeSession.__new__(RealtimeSession)
    s.registry = registry()
    s._response_item_open = False  # _close_response_item is a no-op (item not open)
    s._active_response = None  # so the finally's `is current_task` skips the clear

    async def _cap(ev):
        events.append(ev)

    s.send_event = _cap
    return s


def _run_generate(session):
    asyncio.run(session._generate_response("resp-1", "item-1", ["text"], {}))


def _has_terminal_done(events):
    dones = [e for e in events if e.get("type") == "response.done"]
    return dones


def test_empty_conversation_emits_response_done():
    events = []
    s = _session_capturing(events)
    s._build_messages = lambda **k: []  # → empty-messages early return
    _run_generate(s)
    assert any(e.get("type") == "error" for e in events)
    dones = _has_terminal_done(events)
    assert len(dones) == 1, (
        f"expected exactly one response.done, got {[e.get('type') for e in events]}"
    )
    _assert_failure(dones[0]["response"])
    assert s._response_done_emitted is True


def test_no_engine_emits_response_done():
    events = []
    s = _session_capturing(events)
    s._build_messages = lambda **k: [{"role": "user", "content": "hi"}]
    s._resolve_engine = lambda: None  # → engine-None early return
    _run_generate(s)
    assert any(e.get("type") == "error" for e in events)
    dones = _has_terminal_done(events)
    assert len(dones) == 1
    _assert_failure(dones[0]["response"])
    assert s._response_done_emitted is True


def _assert_failure(response):
    assert response["status"] == "failed"
    assert "error" not in response
    assert response["output"] == []
    assert response["usage"] is None
    details = response["status_details"]
    assert details["type"] == "failed"
    assert details["error"]["type"] == "server_error"
    assert details["error"]["code"]
    assert details["error"]["message"]


@pytest.mark.parametrize("omni", [False, True])
@pytest.mark.parametrize("failure", [None, MemoryError, RuntimeError])
def test_early_failures_have_a_complete_terminal_response(omni, failure, monkeypatch):
    from yunshu_gateway.realtime import response_omni

    monkeypatch.setattr(response_omni, "_omni_realtime_active", lambda r: omni)
    events = []
    s = _session_capturing(events)
    s._last_user_audio = None
    s._latest_user_image_ref = lambda: None
    s._partial_text = "previous response"

    def build(**kw):
        if failure:
            raise failure("private detail")
        return []

    s._build_messages = build
    _run_generate(s)
    (done,) = _has_terminal_done(events)
    _assert_failure(done["response"])
    assert "private detail" not in str(done)


@pytest.mark.asyncio
async def test_a_failed_partial_item_is_the_terminal_output():
    events = []
    s = _session_capturing(events)
    s._response_item_open = True
    s._resp_audio = False
    s._partial_text = "partial answer"
    await s._fail_response("resp-1", "item-1", "Generation failed", "generation_failed")
    (closed,) = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    (done,) = _has_terminal_done(events)
    assert done["response"]["output"] == [closed]
    assert closed["content"] == [{"type": "text", "text": "partial answer"}]


@pytest.mark.asyncio
async def test_an_asr_exception_is_reported_to_the_client():
    from types import SimpleNamespace

    events = []
    s = _session_capturing(events)
    s._models_left = []
    s.session = SimpleNamespace(input_audio_format="pcm16")

    async def failed():
        raise RuntimeError("private detail")

    s._asr_ready = failed
    assert not await s._transcribe_committed(b"\0\0" * 100, "user-1", None)
    (error,) = [e for e in events if e["type"].endswith("transcription.failed")]
    assert error["item_id"] == "user-1" and error["content_index"] == 0
    assert error["error"]["code"] == "transcription_failed"
    assert "private detail" not in str(error)


@pytest.mark.asyncio
async def test_failure_keeps_closed_tool_output_and_reported_usage():
    from types import SimpleNamespace

    events = []
    s = _session_capturing(events)
    s._partial_text = "answer"
    tool = {
        "id": "tool-1",
        "type": "function_call",
        "name": "lookup",
        "arguments": "{}",
        "call_id": "call-1",
        "status": "completed",
    }
    s._response_outputs = {1: tool}
    s._response_item_open = True
    s._resp_audio = False
    s._response_pipeline = SimpleNamespace(
        state=SimpleNamespace(prompt_tokens=12, completion_tokens=3)
    )
    await s._fail_response("resp-1", "item-1", "Generation failed", "generation_failed")
    (done,) = _has_terminal_done(events)
    assert done["response"]["output"][1] == tool
    assert done["response"]["output"][0]["id"] == "item-1"
    assert done["response"]["usage"] == {
        "total_tokens": 15,
        "input_tokens": 12,
        "output_tokens": 3,
    }
