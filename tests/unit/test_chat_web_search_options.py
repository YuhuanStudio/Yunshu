"""Chat Completions web_search_options: the Responses search loop answered in chat shape
(scripted generation rounds, fake search provider)."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.server_tools_helpers import FakeSearch
from tests.support.server_tools_responses_helpers import (
    ScriptedResponses,
    call,
    scripted_responses_round,
    text,
)
from yunshu_gateway.routers import chat
from yunshu_gateway.server_tools import responses_loop, search
from yunshu_gateway.server_tools.chat_bridge import (
    messages_to_input,
    to_responses_request,
)
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
from yunshu_gateway.wire.parsers.openai_messages import extract_messages


@pytest.fixture
def make(monkeypatch):
    search.set_provider_for_tests(None)

    async def front(req, request):
        return extract_messages(req.messages), None

    monkeypatch.setattr(chat, "_chat_front", front)

    def _make(rounds):
        inner = ScriptedResponses(rounds)
        monkeypatch.setattr(
            responses_loop, "engine_round", scripted_responses_round(inner)
        )
        app = FastAPI()
        app.state.registry = registry()
        app.include_router(chat.router, prefix="/v1")
        return TestClient(app), inner

    yield _make
    search.set_provider_for_tests(None)


def body(**kw):
    return {
        "model": "m",
        "messages": [{"role": "user", "content": "查詢今日台北天氣"}],
        "web_search_options": {},
        **kw,
    }


def test_non_stream_annotations(make):
    search.set_provider_for_tests(fake := FakeSearch())
    c, inner = make(
        [
            [call("web_search", {"query": "台北天氣"})],
            [text("Yunshu is a local engine [1]. MLX too [2].")],
        ]
    )
    r = c.post("/v1/chat/completions", json=body())
    assert r.status_code == 200, r.text
    m = r.json()
    assert m["object"] == "chat.completion"
    msg = m["choices"][0]["message"]
    assert m["choices"][0]["finish_reason"] == "stop"
    anns = msg["annotations"]
    assert [a["url_citation"]["url"] for a in anns] == [
        "https://example.com/yunshu",
        "https://ml-explore.github.io/mlx",
    ]
    for a in anns:
        uc = a["url_citation"]
        assert a["type"] == "url_citation"
        assert msg["content"][uc["start_index"] : uc["end_index"]] in ("[1]", "[2]")
    # two rounds of 10 + 5: the prompt is the context held (the last round's), the completion
    # everything generated; the sums are under x_yunshu.server_tools
    assert m["usage"]["prompt_tokens"] == 10 and m["usage"]["completion_tokens"] == 10
    assert m["x_yunshu"]["server_tools"]["input_tokens"] == 20
    assert fake.calls[0]["query"] == "台北天氣"
    assert [t.name for t in inner.requests[0].tools] == ["web_search"]


def test_stream(make):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make(
        [[call("web_search", {"query": "q"})], [text("Answer [1].")]],
    )
    r = c.post(
        "/v1/chat/completions",
        json=body(stream=True, stream_options={"include_usage": True}),
    )
    assert r.status_code == 200, r.text
    frames = [ln[6:] for ln in r.text.split("\n") if ln.startswith("data: ")]
    assert frames[-1] == "[DONE]"
    chunks = [json.loads(f) for f in frames[:-1]]
    assert all(c_["object"] == "chat.completion.chunk" for c_ in chunks)
    content = "".join(
        c_["choices"][0]["delta"].get("content", "") for c_ in chunks if c_["choices"]
    )
    assert content == "Answer [1]."
    statuses = [
        c_["x_yunshu"]["web_search"]["status"] for c_ in chunks if "x_yunshu" in c_
    ]
    assert "searching" in statuses and "completed" in statuses
    ann = [
        c_["choices"][0]["delta"]["annotations"]
        for c_ in chunks
        if c_["choices"] and "annotations" in c_["choices"][0]["delta"]
    ]
    assert len(ann) == 1
    uc = ann[0][0]["url_citation"]
    assert content[uc["start_index"] : uc["end_index"]] == "[1]"
    assert chunks[0]["choices"][0]["delta"]["role"] == "assistant"
    finish = [c_["choices"][0]["finish_reason"] for c_ in chunks if c_["choices"]]
    assert finish[-1] == "stop"
    assert chunks[-1]["usage"]["completion_tokens"] > 0


def test_client_function_call_passes_through(make):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make([[call("lookup", {"k": 1}, "call_x")]])
    r = c.post(
        "/v1/chat/completions",
        json=body(
            tools=[
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {"type": "object"}},
                }
            ]
        ),
    )
    assert r.status_code == 200, r.text
    ch = r.json()["choices"][0]
    assert ch["finish_reason"] == "tool_calls"
    assert ch["message"]["tool_calls"][0]["function"]["name"] == "lookup"


def test_request_mapping():
    req = ChatCompletionRequest(
        model="m",
        messages=[
            {"role": "system", "content": "s"},
            {"role": "user", "content": "u"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "c1", "function": {"name": "f", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "c1", "content": "out"},
        ],
        web_search_options={
            "search_context_size": "low",
            "user_location": {"type": "approximate", "approximate": {"city": "Taipei"}},
        },
    )
    items = messages_to_input(extract_messages(req.messages))
    assert [i.get("type") for i in items] == [
        "message",
        "message",
        "function_call",
        "function_call_output",
    ]
    rr = to_responses_request(req, extract_messages(req.messages))
    web = rr.tools[0].model_dump()
    assert web["type"] == "web_search" and web["search_context_size"] == "low"
    assert web["user_location"]["approximate"]["city"] == "Taipei"


def test_extra_fields_are_forwarded_and_unsupported_parts_refused():
    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "q"}],
        web_search_options={},
        logprobs=True,
        top_logprobs=3,
        min_tokens=2,
        stop_token_ids=[7],
        logit_bias={5: -1.0},
    )
    rr = to_responses_request(req, extract_messages(req.messages))
    assert rr.logprobs and rr.top_logprobs == 3 and rr.min_tokens == 2
    assert rr.stop_token_ids == [7] and rr.logit_bias == {"5": -1.0}
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as e:
        messages_to_input([{"role": "user", "content": [{"type": "hologram"}]}])
    assert e.value.status_code == 400
    clip = {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}}
    assert messages_to_input([{"role": "user", "content": [clip]}])[0]["content"] == [
        clip
    ]


def test_an_opened_page_is_named_by_its_address(make):
    """The search tool also opens pages: the console wrote "Search" with nothing behind it."""
    search.set_provider_for_tests(FakeSearch())
    page = "http://127.0.0.1:9/page"  # refused at once: the row of a page that failed needs its name most
    c, _ = make(
        [
            [call("web_search", {"action": "open_page", "url": page})],
            [text("No.")],
        ]
    )
    r = c.post("/v1/chat/completions", json=body(stream=True))
    frames = [ln[6:] for ln in r.text.split("\n") if ln.startswith("data: {")]
    seen = [
        f["x_yunshu"]["web_search"]
        for f in map(json.loads, frames)
        if "web_search" in (f.get("x_yunshu") or {})
    ]
    assert seen and all(one["url"] == page for one in seen), seen


def test_web_search_options_leaves_the_choice_to_the_model():
    """12-17: forcing round one made every message search (the console turns web search on by default). The chat
    bridge leaves tool_choice to the model, and SPEC-63 (lead 12-19) deletes every remaining
    server-invented steer: a freshness or explicit ask ("查詢今日台北天氣") is the model's
    decision in every thinking mode, guided by the tool description; no forcing machinery
    exists to steer it (rsi/STUDY-63.md §7). A client tool_choice is still honoured."""
    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "查詢今日台北天氣"}],
        web_search_options={},
    )
    rr = to_responses_request(req, extract_messages(req.messages))
    assert rr.tool_choice in (None, "auto")
    req2 = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "x"}],
        web_search_options={},
        tool_choice="none",
    )
    assert (
        to_responses_request(req2, extract_messages(req2.messages)).tool_choice
        == "none"
    )


def test_audio_and_file_parts_are_forwarded():
    audio = {"data": "AAAA", "format": "wav"}
    [item] = messages_to_input(
        [
            {
                "role": "user",
                "content": [
                    {"type": "input_audio", "input_audio": audio},
                    {"type": "file", "file": {"file_id": "file-1", "filename": "a"}},
                ],
            }
        ]
    )
    assert item["content"] == [
        {"type": "input_audio", "input_audio": audio},
        {"type": "input_file", "file_id": "file-1", "filename": "a"},
    ]


@pytest.mark.parametrize("stream", [False, True])
def test_logprobs_come_back(make, monkeypatch, stream):
    search.set_provider_for_tests(FakeSearch())
    c, _ = make([[text("Hi.")]])
    inner_round = responses_loop.engine_round
    entry = {"token": "Hi.", "logprob": -0.5, "bytes": [72], "top_logprobs": []}

    async def with_logprobs(req, request):
        rnd = await inner_round(req, request)
        events = rnd._source

        async def patched():
            async for ev in events:
                if isinstance(ev, dict) and ev["type"] == "response.output_text.delta":
                    ev["logprobs"] = [entry]
                yield ev

        rnd._source = patched()
        return rnd

    monkeypatch.setattr(responses_loop, "engine_round", with_logprobs)
    r = c.post("/v1/chat/completions", json=body(logprobs=True, stream=stream))
    assert r.status_code == 200, r.text
    if stream:
        chunks = [
            json.loads(x[6:]) for x in r.text.split("\n\n") if x.startswith("data: {")
        ]
        got = [
            e
            for ch in chunks
            for choice in ch["choices"]
            for e in (choice.get("logprobs") or {}).get("content") or []
        ]
    else:
        got = r.json()["choices"][0]["logprobs"]["content"]
    assert got == [entry]


def test_interleaved_search_events_keep_call_ids_queries_and_failure_states():
    from yunshu_gateway.server_tools.chat_bridge import _ChunkWriter

    writer = _ChunkWriter("m", False)
    for index, query in enumerate(("first question", "second question")):
        assert (
            writer.feed(
                {
                    "type": "response.output_item.added",
                    "output_index": index,
                    "item": {
                        "type": "web_search_call",
                        "id": f"ws_{index}",
                        "action": {"query": query},
                    },
                }
            )
            == []
        )
    observed = []
    for event in (
        {"type": "response.web_search_call.searching", "output_index": 1},
        {"type": "response.web_search_call.in_progress", "output_index": 0},
        {"type": "response.web_search_call.completed", "output_index": 1},
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": {
                "type": "web_search_call",
                "id": "ws_0",
                "action": {"query": "first question"},
                "status": "failed",
            },
        },
    ):
        for chunk in writer.feed(event):
            observed.append(
                json.loads(chunk.decode().removeprefix("data: "))["x_yunshu"][
                    "web_search"
                ]
            )
    assert observed == [
        {"id": "ws_1", "status": "searching", "query": "second question"},
        {"id": "ws_0", "status": "searching", "query": "first question"},
        {"id": "ws_1", "status": "completed", "query": "second question"},
        {"id": "ws_0", "status": "failed", "query": "first question"},
    ]
