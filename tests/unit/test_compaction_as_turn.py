"""A server-side compaction is asked as the conversation's own next turn (B-537): the same rendered messages and tools
as the turns the cache holds, the instruction last, and no tool call can come of it."""

import json
from types import SimpleNamespace

import pytest

from tests.support.wire_harness import Script, install
from yunshu_engine import answer_now
from yunshu_gateway.request_common import answer_only_extra
from yunshu_gateway.responses_context import (
    ContextError,
    as_next_turn,
    implausibly_short,
    pass_on,
)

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


def test_the_prefix_keeps_the_thinking_mode_the_conversation_renders_in():
    """A Messages conversation without ``thinking`` renders with it off; the engine default (on) would leave the
    cached text at the system message."""
    flag = {"yunshu_answer_now": {"prefill": "S:", "prefix_thinking": False}}
    extra, thinking = answer_now.resolve(flag, None, True)
    assert extra["yunshu_answer_now"]["prefix_thinking"] is False and thinking is False
    extra, _ = answer_now.resolve({"yunshu_answer_now": {"prefill": "S:"}}, None, True)
    assert extra["yunshu_answer_now"]["prefix_thinking"] is True


def test_the_summary_turn_carries_the_requests_thinking_mode():
    req = SimpleNamespace(_answer_only="S:")
    off = answer_only_extra(req, False)["chat_template_kwargs"]["yunshu_answer_now"]
    assert off["prefix_thinking"] is False
    unset = answer_only_extra(req, None)["chat_template_kwargs"]["yunshu_answer_now"]
    assert "prefix_thinking" not in unset
    assert answer_only_extra(SimpleNamespace(_answer_only=""), False) == {}


# output rules of a conversation: none of them may reach its summary
SCHEMA = {
    "type": "object",
    "properties": {"a": {"type": "string"}},
    "required": ["a"],
    "additionalProperties": False,
}
RULES = dict(
    ignore_eos=True,
    min_tokens=50,
    logit_bias={"5": 4.0},
    frequency_penalty=1.0,
    seed=7,
)
RULED = ("json_schema", "stop", "stop_sequences", *RULES)


def _plain(summary):
    for name in RULED:
        value = summary.get(name)
        assert value in (None, False, 0, 0.0, [], {}) or name == "seed", (name, value)
    assert summary.get("seed") != 7
    assert "JSON" not in str(summary["messages"][-1])


def test_responses_summary_takes_no_output_rule(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["S."]))
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "tools": TOOLS,
            "store": False,
            "tool_choice": {"type": "function", "name": "read"},
            "text": {"format": {"type": "json_schema", "name": "s", "schema": SCHEMA}},
            "stop": ["S"],
            "max_output_tokens": 3,
            **RULES,
            "input": [*HISTORY, {"type": "compaction_trigger"}],
        },
    )
    assert r.status_code == 200, r.text
    assert [i["type"] for i in r.json()["output"]] == ["compaction"]
    _plain(engine.calls[-1])
    assert engine.calls[-1]["max_tokens"] > 3


def test_messages_summary_takes_no_output_rule(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["S."]))
    r = client.post(
        "/v1/messages",
        json={
            "model": "m",
            "max_tokens": 3,
            "system": "be brief",
            "tools": MESSAGE_TOOLS,
            "tool_choice": {"type": "tool", "name": "read"},
            "output_config": {"format": {"type": "json_schema", "schema": SCHEMA}},
            "stop_sequences": ["S"],
            **{k: v for k, v in RULES.items() if k != "logit_bias"},
            "messages": [
                {"role": "user", "content": "the code is 41 " * 20000},
                {"role": "assistant", "content": "noted"},
                {"role": "user", "content": "which code?"},
            ],
            "context_management": {
                "edits": [
                    {
                        "type": "compact_20260112",
                        "trigger": {"type": "input_tokens", "value": 50000},
                        "pause_after_compaction": True,
                    }
                ]
            },
        },
        headers={"anthropic-beta": "compact-2026-01-12"},
    )
    assert r.status_code == 200, r.text
    _plain(engine.calls[0])
    assert engine.calls[0]["max_tokens"] > 3


def test_a_few_tokens_are_no_summary_of_a_long_conversation():
    assert implausibly_short(2, 40000)
    assert not implausibly_short(300, 40000)
    assert not implausibly_short(2, 150)  # a short history may be summed up briefly


@pytest.mark.parametrize("status", [429, 499, 503])
def test_a_refusal_is_passed_on_not_asked_again(status):
    with pytest.raises(ContextError) as got:
        pass_on(status, "no")
    assert got.value.status == status
    pass_on(400, "the turn form's own fault")  # the old form is asked then


def test_a_salted_conversation_is_not_summed_up_in_the_shared_cache():
    """The salt is kept for the turn form and for the chat form that stands in for it."""
    request = SimpleNamespace(state=SimpleNamespace())
    as_next_turn(SimpleNamespace(cache_salt="team-a"), request, [])
    assert request.state.compaction_salt == "team-a"
    plain = SimpleNamespace(state=SimpleNamespace())
    as_next_turn(SimpleNamespace(), plain, [])
    assert not hasattr(plain.state, "compaction_salt")
