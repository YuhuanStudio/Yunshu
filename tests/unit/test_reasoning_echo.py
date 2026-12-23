"""A client that drops ``reasoning_content`` gets the call's reasoning put back (B-198)."""

from __future__ import annotations

import pytest

from tests.support.wire_clients import tool_text
from tests.support.wire_harness import Script, install
from yunshu_gateway import reasoning_echo

TOOL = {
    "type": "function",
    "function": {"name": "ls", "parameters": {"type": "object"}},
}
ASK = {"role": "user", "content": "list"}


def _turn(client, messages, stream):
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "scripted",
            "messages": messages,
            "tools": [TOOL],
            "stream": stream,
        },
    )
    assert r.status_code == 200, r.text
    return r


@pytest.mark.parametrize("stream", [False, True])
def test_the_dropped_reasoning_comes_back(monkeypatch, stream):
    script = Script(pieces=[("I should list.", "reasoning"), tool_text("ls", {})])
    client, engine = install(monkeypatch, script)
    first = _turn(client, [ASK], stream)
    if stream:
        import json

        calls = [
            c
            for line in first.text.splitlines()
            if line.startswith("data: {")
            for ch in json.loads(line[6:])["choices"]
            for c in ch["delta"].get("tool_calls") or []
            if c.get("id")
        ]
        call_id = calls[0]["id"]
    else:
        call_id = first.json()["choices"][0]["message"]["tool_calls"][0]["id"]
    function = {"name": "ls", "arguments": "{}"}
    call = {"id": call_id, "type": "function", "function": function}
    history = [
        ASK,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": call_id, "content": "a.txt"},
    ]
    _turn(client, history, stream)
    seen = engine.calls[-1]["messages"]
    [turn] = [m for m in seen if m["role"] == "assistant"]
    assert turn["reasoning_content"] == "I should list."


def test_a_client_that_sends_the_field_is_left_alone():
    reasoning_echo.remember("call_x", "plan")
    call = {"id": "call_x"}
    messages = [
        {"role": "assistant", "tool_calls": [call], "reasoning_content": ""},
        {"role": "assistant", "tool_calls": [{"id": "call_unknown"}]},
    ]
    reasoning_echo.restore(messages)
    assert messages[0]["reasoning_content"] == ""
    assert "reasoning_content" not in messages[1]
