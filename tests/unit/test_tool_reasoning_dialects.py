"""A client that drops the reasoning of a tool turn gets it back on chat, Messages and Responses;
only its own, and nothing is kept with the cache store off (B-198)."""

from __future__ import annotations

import json

import pytest

from tests.support.wire_clients import tool_text
from tests.support.wire_harness import Script, install

PLAN = "I should list."
ASK = {"role": "user", "content": "list"}
SCHEMA = {"type": "object"}


def _post(client, path, body, headers=None):
    r = client.post(path, json={"model": "scripted", **body}, headers=headers or {})
    assert r.status_code == 200, r.text
    return r


def _events(r):
    return [
        json.loads(line[6:])
        for line in r.text.splitlines()
        if line.startswith("data: {")
    ]


def _chat(client, stream, headers=None, **extra):
    tool = {"type": "function", "function": {"name": "ls", "parameters": SCHEMA}}
    base = {"tools": [tool], "stream": stream, **extra}
    path = "/v1/chat/completions"
    r = _post(client, path, {"messages": [ASK], **base}, headers)
    if stream:
        [first] = [
            c
            for e in _events(r)
            for ch in e["choices"]
            for c in ch["delta"].get("tool_calls") or []
            if c.get("id")
        ]
    else:
        [first] = r.json()["choices"][0]["message"]["tool_calls"]
    function = {"name": "ls", "arguments": "{}"}
    call = {"id": first["id"], "type": "function", "function": function}
    history = [
        ASK,
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": first["id"], "content": "a.txt"},
    ]
    return path, {"messages": history, **base}


def _messages(client, stream, headers=None, **extra):
    base = {
        "tools": [{"name": "ls", "input_schema": SCHEMA}],
        "max_tokens": 2048,
        "stream": stream,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        **extra,
    }
    r = _post(client, "/v1/messages", {"messages": [ASK], **base}, headers)
    blocks = (
        [e["content_block"] for e in _events(r) if e["type"] == "content_block_start"]
        if stream
        else r.json()["content"]
    )
    [use] = [b for b in blocks if b["type"] == "tool_use"]
    use = {"type": "tool_use", "id": use["id"], "name": "ls", "input": {}}
    result = {"type": "tool_result", "tool_use_id": use["id"], "content": "a.txt"}
    history = [
        ASK,
        {"role": "assistant", "content": [use]},
        {"role": "user", "content": [result]},
    ]
    return "/v1/messages", {"messages": history, **base}


def _responses(client, stream, headers=None, **extra):
    base = {
        "tools": [{"type": "function", "name": "ls", "parameters": SCHEMA}],
        "stream": stream,
        "store": False,
        **extra,
    }
    r = _post(client, "/v1/responses", {"input": "list", **base}, headers)
    output = _events(r)[-1]["response"]["output"] if stream else r.json()["output"]
    [call] = [i for i in output if i["type"] == "function_call"]
    history = [
        ASK,
        {k: call[k] for k in ("type", "call_id", "name", "arguments")},
        {"type": "function_call_output", "call_id": call["call_id"], "output": "a"},
    ]
    return "/v1/responses", {"input": history, **base}


DIALECTS = [_chat, _messages, _responses]


def _script(monkeypatch):
    return install(
        monkeypatch, Script(pieces=[(PLAN, "reasoning"), tool_text("ls", {})])
    )


def _replayed(engine):
    [turn] = [m for m in engine.calls[-1]["messages"] if m["role"] == "assistant"]
    return turn.get("reasoning_content")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", DIALECTS)
def test_the_dropped_reasoning_comes_back(monkeypatch, dialect, stream):
    client, engine = _script(monkeypatch)
    path, body = dialect(client, stream)
    _post(client, path, body)
    assert _replayed(engine) == PLAN


@pytest.mark.parametrize("dialect", DIALECTS)
def test_nothing_is_kept_with_the_cache_store_off(monkeypatch, dialect):
    client, engine = _script(monkeypatch)
    path, body = dialect(client, False, {"X-Yunshu-Cache-Store": "off"})
    _post(client, path, body)
    assert not _replayed(engine)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_another_salt_gets_nothing(monkeypatch, dialect):
    client, engine = _script(monkeypatch)
    path, body = dialect(client, False, cache_salt="one")
    _post(client, path, {**body, "cache_salt": "two"})
    assert not _replayed(engine)
    _post(client, path, body)
    assert _replayed(engine) == PLAN


def _closing(client, dialect, stream):
    """A tool conversation whose turn ends in a text answer, and the follow-up that replays it without its reasoning."""
    again = {"role": "user", "content": "again"}
    tool = {"name": "ls", "parameters": SCHEMA}
    if dialect == "chat":
        base = {"tools": [{"type": "function", "function": tool}], "stream": stream}
        path = "/v1/chat/completions"
        first = {"messages": [ASK], **base}
        second = {
            "messages": [ASK, {"role": "assistant", "content": "done"}, again],
            **base,
        }
    elif dialect == "messages":
        base = {
            "tools": [{"name": "ls", "input_schema": SCHEMA}],
            "max_tokens": 2048,
            "stream": stream,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
        }
        path = "/v1/messages"
        first = {"messages": [ASK], **base}
        answer = {"role": "assistant", "content": [{"type": "text", "text": "done"}]}
        second = {"messages": [ASK, answer, again], **base}
    else:
        base = {
            "tools": [{"type": "function", **tool}],
            "stream": stream,
            "store": False,
        }
        path = "/v1/responses"
        first = {"input": "list", **base}
        answer = {
            "type": "message",
            "role": "assistant",
            "content": [{"type": "output_text", "text": "done"}],
        }
        second = {"input": [ASK, answer, again], **base}
    _post(client, path, first)
    _post(client, path, second)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("dialect", ["chat", "messages", "responses"])
def test_the_closing_answer_of_a_tool_turn_keeps_its_reasoning(
    monkeypatch, dialect, stream
):
    client, engine = install(monkeypatch, Script(pieces=[(PLAN, "reasoning"), "done"]))
    _closing(client, dialect, stream)
    assert _replayed(engine) == PLAN
