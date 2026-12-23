"""A server-side compaction is asked as the conversation's own next turn (B-537): the same rendered messages and tools
as the turns the cache holds, the instruction last, and no tool call can come of it."""

import json

from tests.support.wire_harness import Script, install

TOOLS = [
    {
        "type": "function",
        "name": "read",
        "description": "Read one file.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    }
]
MESSAGE_TOOLS = [
    {
        "name": "read",
        "description": "Read one file.",
        "input_schema": {"type": "object", "properties": {"path": {"type": "string"}}},
    }
]


def _msg(role, text, kind="input_text"):
    return {"type": "message", "role": role, "content": [{"type": kind, "text": text}]}


HISTORY = [
    _msg("developer", "Answer in English."),
    _msg("user", "the code is 41"),
    _msg("assistant", "noted", "output_text"),
]


def _same_opening(turn, summary):
    assert summary["messages"][: len(turn["messages"])] == turn["messages"]
    assert json.dumps(summary.get("tools"), sort_keys=True) == json.dumps(
        turn.get("tools"), sort_keys=True
    )
    assert "chat_template_kwargs" in summary
    assert "yunshu_answer_now" in summary["chat_template_kwargs"]


def test_responses_trigger_renders_like_the_turn(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["S."]))
    body = {"model": "m", "instructions": "be brief", "tools": TOOLS, "store": False}
    assert (
        client.post("/v1/responses", json={**body, "input": HISTORY}).status_code == 200
    )
    r = client.post(
        "/v1/responses",
        json={**body, "input": [*HISTORY, {"type": "compaction_trigger"}]},
    )
    assert r.status_code == 200, r.text
    assert [i["type"] for i in r.json()["output"]] == ["compaction"]
    _same_opening(engine.calls[0], engine.calls[-1])


def test_compact_endpoint_renders_like_the_turn(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["S."]))
    body = {"model": "m", "instructions": "be brief", "tools": TOOLS}
    turn = {**body, "input": HISTORY, "store": False}
    assert client.post("/v1/responses", json=turn).status_code == 200
    r = client.post("/v1/responses/compact", json={**body, "input": HISTORY})
    assert r.status_code == 200, r.text
    _same_opening(engine.calls[0], engine.calls[-1])


def test_a_call_in_the_summary_turn_is_not_delivered(monkeypatch):
    call = '<tool_call>{"name": "read", "arguments": {"path": "a"}}</tool_call>'
    client, engine = install(monkeypatch, Script(pieces=["S. ", call]))
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "tools": TOOLS,
            "store": False,
            "input": [*HISTORY, {"type": "compaction_trigger"}],
        },
    )
    assert r.status_code == 200
    out = r.json()["output"]
    assert [i["type"] for i in out] == ["compaction"]


def test_messages_compaction_renders_like_the_turn(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["S."]))
    history = [
        {"role": "user", "content": "the code is 41 " * 20000},
        {"role": "assistant", "content": "noted"},
        {"role": "user", "content": "which code?"},
    ]
    body = {
        "model": "m",
        "max_tokens": 64,
        "system": "be brief",
        "tools": MESSAGE_TOOLS,
        "messages": history,
    }
    assert client.post("/v1/messages", json=body).status_code == 200
    r = client.post(
        "/v1/messages",
        json={
            **body,
            "context_management": {
                "edits": [
                    {
                        "type": "compact_20260112",
                        "trigger": {"type": "input_tokens", "value": 50000},
                    }
                ]
            },
        },
        headers={"anthropic-beta": "compact-2026-01-12"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["content"][0]["type"] == "compaction", r.json()["content"]
    turn, summary = engine.calls[0], engine.calls[1]
    _same_opening(turn, summary)
