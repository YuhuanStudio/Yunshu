"""A session.update that names another model while a reply is streaming: the reply is still read with the
formats of the engine that generated it (B-507)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from tests.support.engine_outputs import engine_out
from tests.support.realtime_audio_support import _make_session
from yunshu_engine import tool_format
from yunshu_gateway.realtime.conversation import ConversationItem

_CALL = '<tool_call>{"name": "f", "arguments": {}}</tool_call>'


class _LLM:
    def __init__(self, path, switch=None, hang=False):
        self._model_path, self._switch, self._hang = path, switch, hang

    async def generate_stream(self, **kw):
        yield engine_out(new_text="<think>x</think>Sure. ", finish_reason=None)
        if self._switch:
            self._switch()
        yield engine_out(new_text=_CALL, finish_reason=None)
        if self._hang:
            await asyncio.sleep(30)
        yield engine_out(new_text="", finish_reason="stop")


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel", [False, True])
async def test_reply_is_parsed_with_the_engine_that_wrote_it(monkeypatch, cancel):
    s = _make_session()
    other = _LLM("/models/b")

    def switch():
        s.session.model = "b"

    mine = _LLM("/models/a", switch, hang=cancel)
    s._initial_engine, s._initial_model = mine, s.session.model
    s.registry.model_manager = None
    s.registry.get_engine = lambda: SimpleNamespace(is_loaded=True, **vars(other))
    s.session.modalities = ["text"]
    s.session.tools = [{"type": "function", "name": "f", "parameters": {}}]
    asked_formats, asked_reasoning = [], []
    real = tool_format.tool_formats
    monkeypatch.setattr(
        tool_format, "tool_formats", lambda e: asked_formats.append(e) or real(e)
    )
    reasoning = s._reasoning_model

    def _spy(*a, **kw):
        out = reasoning(*a, **kw)
        asked_reasoning.append(out)
        return out

    s._reasoning_model = _spy
    s.conversation.add_item(
        ConversationItem(
            "u", "message", role="user", content=[{"type": "input_text", "text": "hi"}]
        )
    )
    await s._handle_response_create({})
    task = s._active_response
    if cancel:
        for _ in range(200):
            await asyncio.sleep(0.01)
            if s.session.model == "b":
                break
        await asyncio.sleep(0.05)
        await s._handle_response_cancel({})
    else:
        await task
    assert s.session.model == "b"
    assert asked_formats and all(e is mine for e in asked_formats)
    assert asked_reasoning and set(asked_reasoning) == {"/models/a"}
