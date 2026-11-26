"""Golden of the events a realtime text turn sends (text deltas, tool calls, error), recorded on the
code before the text / tool delta emission moved onto the wire pipeline. The engine is scripted; ids
and times are normalised. Regenerate only on an intended wire change: YUNSHU_REGEN_STREAM_GOLDEN=1.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.realtime_audio_support import _make_session
from yunshu_gateway.realtime.conversation import ConversationItem

GOLDEN = Path(__file__).parent.parent / "fixtures" / "realtime_golden.json"
_ID = re.compile(r"\b(evt|event|resp|item|call|conv|msg|rs|fc)_[0-9A-Za-z]{6,}")
_NUM = re.compile(r'"(created_at|audio_end_ms|duration_ms|start_time|time)": ?[0-9.]+')


def _out(text, finish=None, **kw):
    return SimpleNamespace(
        token_text=text,
        finish_reason=finish,
        error=kw.get("error"),
        prompt_tokens=kw.get("prompt_tokens", 4),
        completion_tokens=kw.get("completion_tokens", 0),
        reasoning_tokens=0,
        cached_tokens=0,
        current_state=kw.get("state"),
        logprobs=None,
    )


SCENARIOS = {
    "text": [
        _out("Hello", None, completion_tokens=1),
        _out(" there", "stop", completion_tokens=2),
    ],
    "tool_call": [
        _out(
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>',
            "stop",
            completion_tokens=9,
        )
    ],
    "error": [_out("par", None, completion_tokens=1), _out("", "error", error="boom")],
    "empty": [_out("", "stop")],
    "think_inline": [
        _out("<think>plan</think>", None, completion_tokens=3),
        _out("Answer", "stop", completion_tokens=5),
    ],
    "reasoning_state": [
        _out("plan", None, completion_tokens=1, state="reasoning"),
        _out("Answer", "stop", completion_tokens=3),
    ],
    "no_engine_count": [_out("a"), _out("b", "stop")],
    "tool_choice_none": [
        _out(
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Paris"}}</tool_call>',
            "stop",
            completion_tokens=9,
        )
    ],
    "tool_after_text": [
        _out("Checking. ", None, completion_tokens=2),
        _out(
            '<tool_call>{"name": "get_weather", "arguments": {"city": "Rome"}}</tool_call>',
            "stop",
            completion_tokens=11,
        ),
    ],
}
TOOLS = [
    {
        "type": "function",
        "name": "get_weather",
        "description": "Weather for a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
    }
]


class _LLM:
    def __init__(self, outs):
        self.outs = outs

    async def generate_stream(self, **kw):
        for o in self.outs:
            yield o


def _manager(engine):
    entry = SimpleNamespace(is_loaded=True, engine=engine)
    return SimpleNamespace(list_entries=lambda: [entry])


def _norm(events) -> list:
    text = json.dumps(events, sort_keys=True, ensure_ascii=False)
    text = _ID.sub(r"\1_ID", text)
    text = _NUM.sub(r'"\1": 0', text)
    return json.loads(text)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(SCENARIOS))
async def test_realtime_text_turn_equals_golden(name):
    s = _make_session()
    s._initial_engine = _LLM(SCENARIOS[name])
    s._initial_model = s.session.model
    s.session.modalities = ["text"]
    if name in ("tool_call", "tool_choice_none", "tool_after_text"):
        s.session.tools = TOOLS
    if name == "tool_choice_none":
        s.session.tool_choice = "none"
    s.conversation.add_item(
        ConversationItem(
            "item_user",
            "message",
            role="user",
            content=[{"type": "text", "text": "hi"}],
        )
    )
    await s._handle_response_create({})
    for _ in range(300):
        await asyncio.sleep(0.01)
        if any(e["type"] == "response.done" for e in s.ws.sent):
            break
    got = _norm(s.ws.sent)
    assert any(e["type"] == "response.done" for e in got), [e["type"] for e in got]
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        g = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
        g[name] = got
        print("GOLDEN-BEGIN", json.dumps({name: got}), "GOLDEN-END")
        GOLDEN.write_text(
            json.dumps(g, indent=1, ensure_ascii=False, sort_keys=True) + "\n"
        )
    assert got == json.loads(GOLDEN.read_text())[name]
