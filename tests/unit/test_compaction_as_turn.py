"""A server-side compaction is asked as the conversation's own next turn (B-537): the same rendered messages and tools
as the turns the cache holds, the instruction last, and no tool call can come of it."""

import json
import threading
import time
import types
from types import SimpleNamespace

import pytest
from fastapi.responses import JSONResponse

from tests.support.wire_harness import Script, install
from yunshu_engine import answer_now
from yunshu_gateway import responses_context, x_yunshu
from yunshu_gateway.request_common import answer_only_extra
from yunshu_gateway.responses_context import (
    ContextError,
    implausibly_short,
    pass_on,
)
from yunshu_gateway.routers import anthropic as anthropic_router
from yunshu_gateway.routers import responses as responses_router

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
    separate = _separate_form(monkeypatch)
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
    assert separate == []  # the turn form ran, not the old one in its place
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


def _separate_form(monkeypatch) -> list:
    """Records every summary asked through chat completions."""
    real, asked = responses_context.summarize, []

    async def spy(*args, **kw):
        asked.append(args[1])
        return await real(*args, **kw)

    monkeypatch.setattr(responses_context, "summarize", spy)
    return asked


LONG = [
    {"role": "user", "content": "the code is 41 " * 20000},
    {"role": "assistant", "content": "noted"},
    {"role": "user", "content": "which code?"},
]
COMPACT = {
    "edits": [
        {
            "type": "compact_20260112",
            "trigger": {"type": "input_tokens", "value": 50000},
            "pause_after_compaction": True,
        }
    ]
}


def _messages(client, **kw):
    body = {
        "model": "m",
        "max_tokens": 50000,
        "messages": LONG,
        "context_management": COMPACT,
    }
    return client.post("/v1/messages", json={**body, **kw})


def test_a_background_response_that_compacts_completes(monkeypatch):
    """The summary run shares the client's request: it must not take the id the runner gave the reply."""
    client, engine = install(monkeypatch, Script(pieces=["S."]))
    body = {
        "model": "m",
        "input": [_msg("user", "the code is 41 " * 400), _msg("user", "which?")],
        "context_management": [{"type": "compaction", "compact_threshold": 200}],
        "background": True,
    }
    with client:
        queued = client.post("/v1/responses", json=body).json()
        end = time.monotonic() + 20
        while time.monotonic() < end:
            got = client.get(f"/v1/responses/{queued['id']}").json()
            if got["status"] not in ("queued", "in_progress"):
                break
            time.sleep(0.02)
    assert got["status"] == "completed", got
    assert len(engine.calls) == 2  # the summary and the reply


def test_a_cancel_of_the_request_stops_the_summary_that_runs_for_it():
    from fastapi import Request

    from yunshu_engine.request_tracker import current_request_info
    from yunshu_gateway.responses_context import hidden_run

    info = x_yunshu.RequestInfo("r1", "POST", "/v1/responses")
    token = current_request_info.set(info)
    try:
        with hidden_run(Request({"type": "http", "state": {}})):
            running = types.SimpleNamespace(
                cancelled=False, cancel_event=threading.Event()
            )
            current_request_info.get().gen = running  # as RequestTracker.register does
            assert info.gen is None
            info.stop()
            assert running.cancelled and running.cancel_event.is_set()
        assert info.hidden is None and info.cancel_requested
    finally:
        current_request_info.reset(token)


def test_messages_holds_the_replys_tokens_not_the_summarys(monkeypatch):
    held = []
    monkeypatch.setattr(x_yunshu, "reserve_quota", held.append)
    client, _ = install(monkeypatch, Script(pieces=["S. " * 50]))
    r = _messages(client)
    assert r.status_code == 200, r.text
    assert held[0] == 50000  # a request holds once: the first call is the hold


def test_the_forced_think_grammar_does_not_reach_the_summary(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["S. " * 50]))
    r = _messages(client, thinking={"type": "enabled", "budget_tokens": 1024})
    assert r.status_code == 200, r.text
    assert "<think>" not in str(engine.calls[0].get("json_schema"))


def test_the_turn_form_keeps_thinking_adapter_and_salt(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["S. " * 50]))
    separate = _separate_form(monkeypatch)
    r = _messages(
        client,
        thinking={"type": "enabled", "budget_tokens": 1024},
        lora_adapter="mine",
        cache_salt="team-a",
    )
    assert r.status_code == 200, r.text
    assert separate == []
    call = engine.calls[0]
    flag = call["chat_template_kwargs"]["yunshu_answer_now"]
    assert flag["prefix_thinking"] is True
    assert call.get("lora_adapter") == "mine"
    assert call.get("cache_salt") == "team-a"


def test_a_summary_too_short_for_its_history_is_not_taken(monkeypatch):
    client, _ = install(monkeypatch, Script(pieces=["S."], prompt_tokens=40000))
    separate = _separate_form(monkeypatch)
    r = _messages(client)
    assert r.status_code == 200, r.text
    assert separate == ["m"]  # the old form was asked instead
    spent = [i for i in r.json()["usage"]["iterations"] if i["type"] == "compaction"][0]
    assert spent["output_tokens"] >= 2 and spent["input_tokens"] >= 80000  # both


def _refuse_the_turn_form(monkeypatch, module, name):
    real = getattr(module, name)

    async def refuse(req, request):
        if req._answer_only:
            return JSONResponse({"error": {"message": "no memory"}}, status_code=503)
        return await real(req, request)

    monkeypatch.setattr(module, name, refuse)


@pytest.mark.parametrize("dialect", ["responses", "messages"])
def test_a_refused_turn_ends_the_request(monkeypatch, dialect):
    client, engine = install(monkeypatch, Script(pieces=["S. " * 50]))
    separate = _separate_form(monkeypatch)
    if dialect == "responses":
        _refuse_the_turn_form(monkeypatch, responses_router, "create_response")
        r = client.post(
            "/v1/responses",
            json={
                "model": "m",
                "store": False,
                "input": [*HISTORY, {"type": "compaction_trigger"}],
            },
        )
    else:
        _refuse_the_turn_form(monkeypatch, anthropic_router, "create_message")
        r = _messages(client)
    assert r.status_code == 503, r.text
    assert separate == [] and engine.calls == []


def test_the_compact_endpoint_keeps_the_fields_that_name_the_cache(monkeypatch):
    client, engine = install(monkeypatch, Script(pieces=["S. " * 50]))
    r = client.post(
        "/v1/responses/compact",
        json={
            "model": "m",
            "input": HISTORY,
            "lora_adapter": "mine",
            "enable_thinking": True,
        },
    )
    assert r.status_code == 200, r.text
    call = engine.calls[0]
    assert call.get("lora_adapter") == "mine"
    assert call["chat_template_kwargs"]["yunshu_answer_now"]["prefix_thinking"] is True
