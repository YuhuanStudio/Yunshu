"""One rule for calls that were not delivered (B-067): a turn never looks like a normal, empty end.
With nothing else delivered the reply is max_tokens / incomplete and says why in x_yunshu; text
delivered beside the call keeps its normal ending."""

from __future__ import annotations

import json

import pytest

from yunshu_engine import tool_format as tf

from .faults.conftest import make_app  # noqa: F401
from .faults.harness import FakeEngine, Script, asgi_call, parse_sse, running_app

UNKNOWN = '<tool_call>{"name": "nope", "arguments": {}}</tool_call>'
MSG = [{"role": "user", "content": "go"}]
TOOL = {"name": "f", "parameters": {"type": "object"}}


def _request(dialect, stream):
    if dialect == "openai":
        body = {"messages": MSG, "tools": [{"type": "function", "function": TOOL}]}
        return "/v1/chat/completions", body | {"model": "m", "stream": stream}
    if dialect == "anthropic":
        tools = [{"name": "f", "input_schema": TOOL["parameters"]}]
        body = {"messages": MSG, "max_tokens": 64, "tools": tools}
        return "/v1/messages", body | {"model": "m", "stream": stream}
    body = {"input": "go", "tools": [{"type": "function", **TOOL}]}
    return "/v1/responses", body | {"model": "m", "stream": stream}


def _ending(dialect, stream, r):
    if not stream:
        body = r.json()
        stats = body.get("x_yunshu") or (body.get("usage") or {}).get("x_yunshu") or {}
        end = (
            body["choices"][0]["finish_reason"]
            if dialect == "openai"
            else body["stop_reason"]
            if dialect == "anthropic"
            else body["status"]
        )
        return end, stats
    end, stats = None, {}
    for _, data in parse_sse(r.text):
        if data == "[DONE]":
            continue
        ev = json.loads(data)
        usage = ev.get("usage") or (ev.get("response") or {}).get("usage") or {}
        stats = ev.get("x_yunshu") or usage.get("x_yunshu") or stats
        if dialect == "openai":
            for choice in ev.get("choices") or []:
                end = choice.get("finish_reason") or end
        elif dialect == "anthropic" and ev["type"] == "message_delta":
            end = ev["delta"]["stop_reason"]
        elif ev.get("type") in ("response.completed", "response.incomplete"):
            end = ev["response"]["status"]
    for line in r.text.splitlines():
        if line.startswith(": yunshu-stats "):
            stats = json.loads(line.removeprefix(": yunshu-stats "))
    return end, stats


NORMAL = {"openai": "stop", "anthropic": "end_turn", "responses": "completed"}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["openai", "anthropic", "responses"])
@pytest.mark.parametrize("words", ["", "Here you go. "])
async def test_an_undeclared_call_alone_is_text(
    make_app,
    dialect,
    stream,
    words,  # noqa: F811
):
    eng = FakeEngine(Script.ok(words, UNKNOWN) if words else Script.ok(UNKNOWN))
    eng._yunshu_tool_formats = (tf.HERMES,)
    app = make_app(eng)
    path, body = _request(dialect, stream)
    async with running_app(app):
        r = await asgi_call(app, "POST", path, body)
    # nothing is lost: what cannot be delivered as a call is text, and the reason is in the stats
    assert r.status == 200 and "nope" in r.text.split("x_yunshu")[0], r.text
    assert '"tool_calls"' not in r.text and '"tool_use"' not in r.text, r.text
    end, stats = _ending(dialect, stream, r)
    assert end == NORMAL[dialect], r.text
    assert stats["tool_calls_not_delivered"] == ["undeclared_tool"], r.text
