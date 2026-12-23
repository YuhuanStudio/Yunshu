"""Responses compaction: /v1/responses/compact, compaction items in input, auto compaction."""

from __future__ import annotations

import json

import httpx
import pytest
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.testclient import TestClient

from tests.support.gateway_registry import fake_request, registry
from yunshu_gateway import conversations_store as cs
from yunshu_gateway import responses_context as ctx
from yunshu_gateway import stored_responses
from yunshu_gateway.reasoning_token import seal_compaction, unseal_compaction
from yunshu_gateway.routers import conversations as conv_router
from yunshu_gateway.routers import responses as resp_mod
from yunshu_gateway.routers import responses_compact
from yunshu_gateway.wire.parsers.responses_messages import convert_to_messages

SUMMARY = "GOAL: port the parser; files: a.py; open: tests"


class Inner:
    def __init__(self):
        self.calls: list = []
        self.stream = False

    async def __call__(self, req, request):
        self.calls.append(req)
        obj = {
            "id": "resp_1",
            "object": "response",
            "created_at": 1,
            "model": "m",
            "status": "completed",
            "output": [
                {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "done"}],
                }
            ],
        }
        if not self.stream:
            return JSONResponse(obj)

        async def gen():
            ev = {"type": "response.completed", "response": obj}
            yield f"event: response.completed\ndata: {json.dumps(ev)}\n\n".encode()

        return StreamingResponse(gen(), media_type="text/event-stream")


@pytest.fixture
def env(tmp_path, monkeypatch):
    monkeypatch.setenv("YUNSHU_CONVERSATIONS_DIR", str(tmp_path / "convs"))
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    cs.reset_store()
    inner = Inner()
    monkeypatch.setattr(resp_mod, "create_response", inner)
    summaries: list = []

    async def fake_summarize(request, model, messages, tools=None):
        summaries.append(
            {
                "model": model,
                "messages": messages,
                "tools": tools,
                "transcript": "\n".join(
                    ln for m in messages if (ln := ctx._transcript_line(m))
                ),
                "instr": messages[0]["content"]
                if messages[0]["role"] == "system"
                else None,
            }
        )
        return SUMMARY, {
            "input_tokens": 50,
            "output_tokens": 10,
            "total_tokens": 60,
        }

    monkeypatch.setattr(ctx, "summarize", fake_summarize)
    # these tests are about what goes into the summary: the turn form has its own (test_compaction_as_turn.py)
    monkeypatch.setattr(ctx, "as_next_turn", lambda *a: None)
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(responses_compact.router, prefix="/v1")
    app.include_router(resp_mod.router, prefix="/v1")
    app.include_router(conv_router.router, prefix="/v1")
    yield TestClient(app), inner, summaries
    cs.reset_store()


def _u(text, role="user"):
    return {"type": "message", "role": role, "content": text}


def test_compact_endpoint_shape(env):
    client, _, summaries = env
    r = client.post(
        "/v1/responses/compact",
        json={
            "model": "m",
            "instructions": "keep file names",
            "input": [
                _u("build a parser"),
                {
                    "type": "message",
                    "role": "assistant",
                    "content": "ok, plan: A then B",
                },
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "read",
                    "arguments": '{"p":"a.py"}',
                },
                {"type": "function_call_output", "call_id": "c1", "output": "print(1)"},
                _u("use rules", role="developer"),
                _u("thanks"),
            ],
        },
    )
    assert r.status_code == 200
    b = r.json()
    assert b["object"] == "response.compaction" and b["id"].startswith("resp_")
    assert isinstance(b["created_at"], int)
    assert b["usage"]["total_tokens"] == 60
    out = b["output"]
    assert [o["type"] for o in out] == ["message", "message", "message", "compaction"]
    assert [o["role"] for o in out[:3]] == ["user", "developer", "user"]
    assert out[0]["content"][0]["text"] == "build a parser"
    cmp_ = out[-1]
    assert cmp_["id"].startswith("cmp_")
    assert cmp_["encrypted_content"].startswith("yunshu1c:")
    sealed = unseal_compaction(cmp_["encrypted_content"])
    assert sealed.startswith(SUMMARY) and "> print(1)" in sealed
    (call,) = summaries
    assert call["instr"] == "keep file names" and call["model"] == "m"
    t = call["transcript"]
    assert "assistant: ok, plan: A then B" in t
    assert "assistant called tool read" in t and "tool result: print(1)" in t


def test_compact_previous_response_id(env):
    client, _, summaries = env
    stored_responses.store_response(
        "resp_prev",
        {
            "id": "resp_prev",
            "output": [
                {
                    "role": "assistant",
                    "type": "message",
                    "content": [{"type": "output_text", "text": "old answer"}],
                }
            ],
            "_input_messages": [{"role": "user", "content": "old question"}],
            "_owner": "",
        },
    )
    r = client.post(
        "/v1/responses/compact",
        json={"model": "m", "previous_response_id": "resp_prev", "input": "new"},
    )
    out = r.json()["output"]
    assert [o["type"] for o in out] == ["message", "message", "compaction"]
    assert out[0]["content"][0]["text"] == "old question"
    assert "assistant: old answer" in summaries[0]["transcript"]
    r = client.post(
        "/v1/responses/compact", json={"model": "m", "previous_response_id": "resp_zz"}
    )
    assert r.status_code == 404


def test_compact_validation(env):
    client, _, _ = env
    assert client.post("/v1/responses/compact", json={"input": "x"}).status_code == 400
    assert client.post("/v1/responses/compact", json={"model": "m"}).status_code == 400
    assert (
        client.post(
            "/v1/responses/compact", json={"model": "m", "input": 3}
        ).status_code
        == 400
    )


def test_compaction_item_in_input(env):
    client, inner, _ = env
    token = seal_compaction("earlier we chose plan B")
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": [
                _u("kept user msg"),
                {"type": "compaction", "id": "cmp_1", "encrypted_content": token},
                {
                    "type": "compaction",
                    "id": "cmp_2",
                    "encrypted_content": "gAAAA-foreign",
                },
                _u("continue"),
            ],
        },
    )
    assert r.status_code == 200
    msgs = convert_to_messages(inner.calls[0])
    assert [m["role"] for m in msgs] == ["user", "user", "user"]
    assert (
        msgs[1]["content"]
        == "Summary of the earlier conversation:\nearlier we chose plan B"
    )
    assert msgs[2]["content"] == "continue"


def test_compaction_round_trip_through_endpoint(env):
    client, inner, _ = env
    out = client.post(
        "/v1/responses/compact", json={"model": "m", "input": [_u("q1"), _u("q2")]}
    ).json()["output"]
    client.post(
        "/v1/responses",
        json={"model": "m", "input": [*out, _u("q3")]},
    )
    msgs = convert_to_messages(inner.calls[0])
    assert [m["content"] for m in msgs][:2] == ["q1", "q2"]
    assert msgs[2]["content"].startswith("Summary of the earlier conversation:\n")
    assert SUMMARY in msgs[2]["content"] and msgs[3]["content"] == "q3"


def _threshold(n):
    return [{"type": "compaction", "compact_threshold": n}]


def test_auto_compaction_over_threshold(env, monkeypatch):
    client, inner, summaries = env
    monkeypatch.setattr(
        ctx, "_count_tokens", lambda _r, msgs, model=None: 5000 if len(msgs) > 1 else 10
    )
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": [
                _u("first"),
                {"type": "message", "role": "assistant", "content": "a"},
                _u("second"),
            ],
            "context_management": _threshold(1000),
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["output"][0]["type"] == "compaction"
    assert unseal_compaction(body["output"][0]["encrypted_content"]) == SUMMARY
    assert body["output"][1]["type"] == "message"
    assert len(summaries) == 1
    seen = inner.calls[0]
    assert seen.context_management is None
    msgs = convert_to_messages(seen)
    assert [m["content"] for m in msgs][:2] == ["first", "second"]
    assert msgs[2]["content"].startswith("Summary of the earlier conversation:")
    assert len(msgs) == 3


def test_auto_compaction_below_threshold(env, monkeypatch):
    client, inner, summaries = env
    monkeypatch.setattr(ctx, "_count_tokens", lambda _r, msgs, model=None: 10)
    r = client.post(
        "/v1/responses",
        json={"model": "m", "input": "hi", "context_management": _threshold(1000)},
    )
    assert [o["type"] for o in r.json()["output"]] == ["message"]
    assert summaries == []
    assert convert_to_messages(inner.calls[0])[0]["content"] == "hi"


def test_auto_compaction_stream_and_conversation(env, monkeypatch):
    client, inner, _ = env
    inner.stream = True
    monkeypatch.setattr(ctx, "_count_tokens", lambda _r, msgs, model=None: 5000)
    cid = client.post(
        "/v1/conversations", json={"items": [_u("old one"), _u("old two")]}
    ).json()["id"]
    with client.stream(
        "POST",
        "/v1/responses",
        json={
            "model": "m",
            "input": "new",
            "stream": True,
            "conversation": cid,
            "context_management": _threshold(10),
        },
    ) as r:
        raw = b"".join(r.iter_bytes()).decode()
    ev = json.loads(next(ln[6:] for ln in raw.split("\n") if ln.startswith("data: {")))
    out = ev["response"]["output"]
    assert out[0]["type"] == "compaction" and out[1]["type"] == "message"
    assert ev["response"]["conversation"] == {"id": cid}
    items = client.get(
        f"/v1/conversations/{cid}/items", params={"order": "asc"}
    ).json()["data"]
    # compaction item is stored; the next turn starts from it
    assert "compaction" in [i["type"] for i in items]
    inner.stream = False
    client.post(
        "/v1/responses", json={"model": "m", "input": "next", "conversation": cid}
    )
    msgs = convert_to_messages(inner.calls[-1])
    contents = [m["content"] for m in msgs]
    assert any(c.startswith("Summary of the earlier conversation:") for c in contents)
    assert contents[-2:] == ["done", "next"] or msgs[-1]["content"] == "next"
    # the user's words stay verbatim beside the summary, as the compacting turn sent them
    assert "old one" in json.dumps(msgs)


def test_threshold_uses_previous_response_chain(env, monkeypatch):
    client, inner, summaries = env
    stored_responses.store_response(
        "resp_p",
        {
            "id": "resp_p",
            "output": [],
            "_input_messages": [{"role": "user", "content": "chain user"}],
            "_owner": "",
        },
    )
    seen_counts: list = []

    def count(_r, msgs, model=None):
        seen_counts.append(len(msgs))
        return 999

    monkeypatch.setattr(ctx, "_count_tokens", count)
    client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": "now",
            "previous_response_id": "resp_p",
            "context_management": _threshold(5),
        },
    )
    assert [n for n in seen_counts if n > 1] == [2]  # the rest size single messages
    assert "chain user" in summaries[0]["transcript"]
    assert inner.calls[0].previous_response_id is None


async def _fake_chat(request):
    body = json.loads(request.content)
    assert request.url.path == "/v1/chat/completions"
    assert body["stream"] is False and body["model"] == "m"
    assert body["max_tokens"] == 321
    # the template's system message follows enable_thinking: forcing it off breaks the history's prefix cache
    assert body["enable_thinking"] is False
    assert body["chat_template_kwargs"] == {
        "yunshu_answer_now": {"prefill": ctx.SUMMARY_PREFILL}
    }
    assert body["messages"][0] == {"role": "system", "content": "sys"}
    assert body["messages"][1] == {"role": "user", "content": "hello"}
    assert body["messages"][-1]["content"].startswith(ctx.COMPACT_PROMPT)
    assert body["tools"][0]["function"]["name"] == "f"
    assert request.headers["authorization"] == "Bearer t"
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": "  the summary  "}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        },
    )


@pytest.mark.asyncio
async def test_summarize_loopback(monkeypatch):
    monkeypatch.setenv("YUNSHU_COMPACT_MAX_TOKENS", "321")

    def fake_client(request):
        return httpx.AsyncClient(
            base_url="http://loop",
            headers={"Authorization": "Bearer t"},
            transport=httpx.MockTransport(_fake_chat),
        )

    from yunshu_gateway.routers import ollama

    monkeypatch.setattr(ollama, "_client", fake_client)
    msgs = ctx._summary_request_messages([{"role": "user", "content": "hello"}], "sys")
    text, usage = await ctx.summarize(
        None, "m", msgs, ctx.chat_tools([{"type": "function", "name": "f"}])
    )
    assert text == "the summary" and usage["total_tokens"] == 10


@pytest.mark.asyncio
async def test_summarize_error_status(monkeypatch):
    def fake_client(request):
        return httpx.AsyncClient(
            base_url="http://loop",
            transport=httpx.MockTransport(
                lambda r: httpx.Response(404, json={"error": {"message": "no model"}})
            ),
        )

    from yunshu_gateway.routers import ollama

    monkeypatch.setattr(ollama, "_client", fake_client)
    with pytest.raises(ctx.ContextError) as ei:
        await ctx.summarize(None, "m", [{"role": "user", "content": "x"}])
    assert ei.value.status == 404 and "no model" in ei.value.message


# ---- prefix reuse, multi-pass folding, streaming progress -------------------


def _msgs(*pairs):
    return [{"role": r, "content": c} for r, c in pairs]


def test_summary_request_keeps_history_as_prefix():
    hist = _msgs(("user", "a"), ("assistant", "b"))
    req = ctx._summary_request_messages(hist, "sys", "be brief")
    assert req[:3] == [{"role": "system", "content": "sys"}, *hist]
    assert req[-1]["role"] == "user" and "be brief" in req[-1]["content"]
    assert req[-1]["content"].startswith(ctx.COMPACT_PROMPT)


def test_safe_boundaries_never_split_tool_call_from_result():
    call = {"role": "assistant", "tool_calls": [{"id": "c1"}, {"id": "c2"}]}
    entries = [
        (None, [{"role": "user", "content": "q1"}]),
        (None, [call]),
        (None, [{"role": "tool", "tool_call_id": "c1", "content": "r"}]),
        (None, [{"role": "user", "content": "mid-call user"}]),
        (None, [{"role": "tool", "tool_call_id": "c2", "content": "r"}]),
        (None, [{"role": "assistant", "content": "done"}]),
        (None, [{"role": "user", "content": "q2"}]),
    ]
    assert ctx.safe_boundaries(entries) == [6]


@pytest.mark.asyncio
async def test_over_window_history_folds_in_passes(monkeypatch):
    # window of 40 "tokens" (1 per message): 3x the window must still summarize, every call
    # under the window, each later pass starting from the previous summary.
    monkeypatch.setattr(ctx, "_context_budget", lambda _r, model: 40)
    monkeypatch.setattr(ctx, "_count_tokens", lambda _r, msgs, model=None: len(msgs))
    entries = [
        (
            None,
            [
                {"role": "user", "content": f"q{i}"},
                {"role": "assistant", "content": f"a{i}"},
            ],
        )
        for i in range(60)
    ]
    calls: list = []

    async def fake(request, model, messages, tools=None):
        calls.append(messages)
        return f"S{len(calls)}", {
            "input_tokens": len(messages),
            "output_tokens": 1,
            "total_tokens": len(messages) + 1,
        }

    monkeypatch.setattr(ctx, "summarize", fake)
    text, usage = await ctx.summarize_history(fake_request(), "m", entries)
    assert text == f"S{len(calls)}" and 2 <= len(calls) <= 8
    assert all(len(m) <= 40 for m in calls)
    assert ctx.SUMMARY_PREFIX + "S1" in calls[1][0]["content"]
    assert usage["input_tokens"] == sum(len(m) for m in calls)


@pytest.mark.asyncio
async def test_single_exchange_over_window_is_an_error(monkeypatch):
    monkeypatch.setattr(ctx, "_context_budget", lambda _r, model: 3)
    monkeypatch.setattr(
        ctx, "_count_tokens", lambda _r, msgs, model=None: len(msgs) * 10
    )
    with pytest.raises(ctx.ContextError) as ei:
        await ctx.summarize_history(
            fake_request(), "m", [(None, [{"role": "user", "content": "x"}])]
        )
    assert ei.value.status == 400


def test_streaming_auto_compaction_sends_bytes_before_summary_returns(env, monkeypatch):
    client, inner, summaries = env
    monkeypatch.setattr(ctx, "_count_tokens", lambda _r, msgs, model=None: 999)
    monkeypatch.setattr(ctx, "_PROGRESS_SECONDS", 0.01)
    import asyncio

    orig = ctx.summarize_history
    gate: dict = {}

    async def slow(*a, **k):
        await asyncio.sleep(0.1)
        return await orig(*a, **k)

    monkeypatch.setattr(ctx, "summarize_history", slow)
    with client.stream(
        "POST",
        "/v1/responses",
        json={
            "model": "m",
            "input": "hi",
            "stream": True,
            "context_management": _threshold(5),
        },
    ) as r:
        chunks = list(r.iter_raw())
    first = chunks[0]
    assert first.startswith(b": compacting")
    assert b"".join(chunks).count(b": compacting") >= 2
    assert inner.calls and inner.calls[0].context_management is None
    assert gate == {}


def _store_chain_of_three_with_middle_evicted():
    for rid, prev, q in (
        ("r1", None, "task statement"),
        ("r2", "r1", "mid"),
        ("r3", "r2", "last"),
    ):
        stored_responses.store_response(
            rid,
            {
                "id": rid,
                "output": [],
                "previous_response_id": prev,
                "_input_messages": [{"role": "user", "content": q}],
                "_owner": "",
            },
        )
    stored_responses.delete_stored_response("r2")


def test_compact_with_evicted_ancestor_is_404_not_truncated_summary(env):
    client, _, summaries = env
    _store_chain_of_three_with_middle_evicted()
    r = client.post(
        "/v1/responses/compact",
        json={"model": "m", "previous_response_id": "r3", "input": "x"},
    )
    assert r.status_code == 404 and summaries == []


def test_threshold_with_evicted_ancestor_is_404_not_truncated_summary(env, monkeypatch):
    client, inner, summaries = env
    _store_chain_of_three_with_middle_evicted()
    monkeypatch.setattr(ctx, "_count_tokens", lambda _r, _m: 999)
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": "now",
            "previous_response_id": "r3",
            "context_management": _threshold(5),
        },
    )
    assert r.status_code == 404 and summaries == []


def test_a_client_that_keeps_its_full_input_is_not_compacted_again(env, monkeypatch):
    """Items before the latest compaction item are covered by its summary, wherever they come from."""
    client, inner, summaries = env
    monkeypatch.setattr(
        ctx,
        "_count_tokens",
        lambda _r, msgs, model=None: (
            5000 if any(m["role"] == "assistant" for m in msgs) else 10
        ),
    )
    token = seal_compaction("what happened before")
    old = [_u(f"old {i}", role) for i in range(10) for role in ("user", "assistant")]
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": [
                *old,
                {"type": "compaction", "id": "cmp_1", "encrypted_content": token},
                _u("next"),
            ],
            "context_management": _threshold(1000),
        },
    )
    assert r.status_code == 200 and summaries == []
    assert [m["content"] for m in convert_to_messages(inner.calls[0])] == [
        *[f"old {i}" for i in range(10)],
        "Summary of the earlier conversation:\nwhat happened before",
        "next",
    ]


def test_a_failed_compaction_in_a_stream_ends_in_response_failed(env, monkeypatch):
    """Codex ignores ``error`` events; ``response.failed`` is what every client reads."""
    client, _inner, _ = env
    monkeypatch.setattr(ctx, "_count_tokens", lambda _r, msgs, model=None: 5000)

    async def broken(*a, **kw):
        raise ctx.ContextError(400, "too long", "context_length_exceeded")

    monkeypatch.setattr(ctx, "compact_entries", broken)
    raw = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": [_u("a"), _u("b")],
            "stream": True,
            "context_management": _threshold(10),
        },
    ).text
    name, data = raw.strip().split("\n\n")[-1].split("\n")
    assert name == "event: response.failed"
    event = json.loads(data[6:])
    assert event["sequence_number"] == 0 and event["response"]["status"] == "failed"
    assert event["response"]["error"] == {
        "code": "context_length_exceeded",
        "message": "too long",
    }


def test_a_full_conversation_refuses_the_turn_instead_of_losing_it(env, monkeypatch):
    client, inner, _ = env
    monkeypatch.setenv("YUNSHU_CONVERSATION_MAX_ITEMS", "4")
    cid = client.post("/v1/conversations", json={"items": [_u("a"), _u("b")]}).json()[
        "id"
    ]
    body = {"model": "m", "input": "c", "conversation": cid}
    assert client.post("/v1/responses", json=body).status_code == 200
    # the accepted turn is saved whole, its reply included, even past the limit
    assert len(cs.get_store().all_items(cid)) == 4
    r = client.post("/v1/responses", json=body)
    assert r.status_code == 400 and "full" in r.json()["error"]["message"]
    assert len(inner.calls) == 1


def test_a_reply_that_crosses_the_limit_is_still_saved(env, monkeypatch):
    client, _inner, _ = env
    cid = client.post("/v1/conversations", json={"items": [_u("a")]}).json()["id"]
    monkeypatch.setenv("YUNSHU_CONVERSATION_MAX_ITEMS", "2")
    ctx._append(
        cid,
        [_u("b")],
        {
            "status": "completed",
            "output": [{"type": "message", "role": "assistant", "content": "r"}],
        },
    )
    assert len(cs.get_store().all_items(cid)) == 3


def test_a_compaction_item_we_cannot_open_drops_nothing(env):
    """Another provider's token says nothing here: the history it came with is all we have."""
    client, inner, _ = env
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": [
                _u("first"),
                _u("answer", "assistant"),
                {"type": "compaction", "id": "cmp_x", "encrypted_content": "gAAAA-x"},
                _u("next"),
            ],
        },
    )
    assert r.status_code == 200
    msgs = convert_to_messages(inner.calls[0])
    assert [m["content"] for m in msgs] == ["first", "answer", "next"]


def test_rules_and_the_users_words_survive_the_next_turn(env):
    client, inner, _ = env
    token = seal_compaction("summary of then")
    r = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "input": [
                _u("DEV RULE", "developer"),
                _u("my request"),
                _u("answer", "assistant"),
                {"type": "compaction", "id": "cmp_1", "encrypted_content": token},
                {"type": "compaction", "id": "cmp_2", "encrypted_content": "foreign"},
                _u("next"),
            ],
        },
    )
    assert r.status_code == 200
    got = [m["content"] for m in convert_to_messages(inner.calls[0])]
    assert got == [
        "DEV RULE",
        "my request",
        "Summary of the earlier conversation:\nsummary of then",
        "next",
    ]


def test_a_compacted_conversation_stays_bounded(env, monkeypatch):
    """The users' messages kept verbatim have a budget, or the history never shrinks and every
    turn past the threshold pays another summary."""
    client, inner, summaries = env

    def tokens(_registry, messages, model=None):
        return sum(len(str(m.get("content") or "")) for m in messages) // 4

    monkeypatch.setattr(ctx, "_count_tokens", tokens)
    cid = client.post(
        "/v1/conversations", json={"items": [_u("DEV RULE", "developer")]}
    ).json()["id"]
    sizes, made = [], []
    for n in range(20):
        r = client.post(
            "/v1/responses",
            json={
                "model": "m",
                "input": f"turn {n} " + "x" * 4000,  # about 1000 tokens
                "conversation": cid,
                "context_management": _threshold(5000),
            },
        )
        assert r.status_code == 200, r.text
        sent = convert_to_messages(inner.calls[-1])
        sizes.append(tokens(None, sent))
        made.append(len(summaries))
        assert any(m["content"] == "DEV RULE" for m in sent)
        assert sent[-1]["content"].startswith(f"turn {n} ") or any(
            str(m["content"]).startswith(f"turn {n} ") for m in sent
        )
    assert max(sizes) <= 6100, sizes
    assert 3 <= made[-1] <= 7, made


def test_a_compacted_conversation_with_images_stays_bounded(env, monkeypatch):
    """The budget counts what is sent: an image is not the word "[image]"."""
    client, inner, summaries = env

    def tokens(_registry, messages, model=None):
        total = 0
        for m in messages:
            content = m.get("content")
            parts = content if isinstance(content, list) else [{"text": content}]
            for p in parts:
                total += 1000 if p.get("type") == "image_url" else 0
                total += len(str(p.get("text") or "")) // 4
        return total

    monkeypatch.setattr(ctx, "_count_tokens", tokens)
    cid = client.post("/v1/conversations", json={}).json()["id"]
    sizes = []
    for _ in range(20):
        r = client.post(
            "/v1/responses",
            json={
                "model": "m",
                "input": [
                    {
                        "type": "message",
                        "role": "user",
                        "content": [
                            {"type": "input_text", "text": "look"},
                            {
                                "type": "input_image",
                                "image_url": "data:image/png;base64,AAAA",
                            },
                        ],
                    }
                ],
                "conversation": cid,
                "context_management": _threshold(5000),
            },
        )
        assert r.status_code == 200, r.text
        sizes.append(tokens(None, convert_to_messages(inner.calls[-1])))
    assert max(sizes) <= 6100, sizes
    assert len(summaries) <= 7, len(summaries)


def test_compaction_keeps_unanswered_call_when_result_arrives_later(env):
    client, _, _ = env
    call = {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"}
    result = {"type": "function_call_output", "call_id": "c1", "output": "ok"}
    response = client.post(
        "/v1/responses/compact", json={"model": "m", "input": [_u("go"), call]}
    )
    assert response.status_code == 200
    output = response.json()["output"]
    assert any(x.get("call_id") == "c1" for x in output)
    # In a stored conversation the result arrives after the compaction item.
    history = [_u("go"), call, output[-1], result]
    retained = ctx._drop_covered(registry(), history, None)
    assert [x.get("type") for x in retained] == [
        "message",
        "function_call",
        "compaction",
        "function_call_output",
    ]
    assert not any(
        x.get("type") == "function_call" for x in ctx._items_to_keep([call, result])
    )


# ── a call whose result is still coming survives compaction on every surface ──
def _pending(kind):
    if kind == "function_call":
        return {"type": kind, "call_id": "c9", "name": "read", "arguments": "{}"}
    return {"type": kind, "call_id": "c9", "name": "apply_patch", "input": "x"}


def _call_ids(items):
    msgs = convert_to_messages(
        resp_mod.ResponsesRequest(model="m", input=items)
        if isinstance(items, list)
        else items
    )
    return [c["id"] for m in msgs for c in m.get("tool_calls") or []]


@pytest.mark.parametrize("kind", ["function_call", "custom_tool_call"])
def test_compact_endpoint_keeps_a_pending_call(env, kind):
    client, _, _ = env
    r = client.post(
        "/v1/responses/compact",
        json={"model": "m", "input": [_u("go"), _pending(kind)]},
    )
    assert r.status_code == 200, r.text
    assert "c9" in _call_ids(ctx.expand_compaction_items(r.json()["output"]))


def _chain():
    stored_responses.store_response(
        "resp_pending",
        {
            "id": "resp_pending",
            "output": [_pending("function_call")],
            "_input_messages": [{"role": "user", "content": "go"}],
            "_owner": "",
        },
    )


def test_compact_endpoint_over_a_chain_keeps_a_pending_call(env):
    client, _, _ = env
    _chain()
    r = client.post(
        "/v1/responses/compact",
        json={
            "model": "m",
            "input": [_u("hurry")],
            "previous_response_id": "resp_pending",
        },
    )
    assert r.status_code == 200, r.text
    assert "c9" in _call_ids(ctx.expand_compaction_items(r.json()["output"]))


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("surface", ["input", "conversation", "chain"])
def test_auto_compaction_keeps_a_pending_call(env, monkeypatch, surface, stream):
    client, inner, summaries = env
    inner.stream = stream
    monkeypatch.setattr(
        ctx, "_count_tokens", lambda _r, msgs, model=None: 5000 if len(msgs) > 1 else 10
    )
    body = {"model": "m", "stream": stream, "context_management": _threshold(1000)}
    if surface == "input":
        body["input"] = [_u("go"), _pending("function_call"), _u("hurry")]
    elif surface == "conversation":
        items = [_u("go"), _pending("function_call")]
        body["conversation"] = client.post(
            "/v1/conversations", json={"items": items}
        ).json()["id"]
        body["input"] = "hurry"
    else:
        _chain()
        body.update(input="hurry", previous_response_id="resp_pending")
    r = client.post("/v1/responses", json=body)
    assert r.status_code == 200, r.text
    assert len(summaries) == 1
    assert "c9" in _call_ids(inner.calls[-1])
    result = {"type": "function_call_output", "call_id": "c9", "output": "ok"}
    if surface == "conversation":  # the result arrives on the next turn
        cid = body["conversation"]
        inner.stream = False
        monkeypatch.setattr(ctx, "_count_tokens", lambda _r, m, model=None: 10)
        client.post(
            "/v1/responses",
            json={"model": "m", "input": [result], "conversation": cid},
        )
        assert "c9" in _call_ids(inner.calls[-1])


def test_a_call_answered_in_the_same_request_is_not_kept(env):
    client, _, _ = env
    _chain()
    result = {"type": "function_call_output", "call_id": "c9", "output": "ok"}
    r = client.post(
        "/v1/responses/compact",
        json={
            "model": "m",
            "input": [result, _u("next")],
            "previous_response_id": "resp_pending",
        },
    )
    assert not any(i["type"] == "function_call" for i in r.json()["output"])


def test_the_task_and_results_survive_the_turn_after_a_compaction(env, monkeypatch):
    """Responses: the users' task stays verbatim and the summary covers the tool loop so far."""
    client, inner, _ = env

    async def transcript(request, model, entries, *a, **k):
        return "\n".join(ctx._transcript_line(m) for _, ms in entries for m in ms), {}

    monkeypatch.setattr(ctx, "summarize_history", transcript)
    monkeypatch.setattr(
        ctx,
        "_count_tokens",
        lambda _r, msgs, model=None: (
            5000 if any(m["role"] == "tool" for m in msgs) else 1
        ),
    )
    call = {"type": "function_call", "call_id": "c1", "name": "read", "arguments": "{}"}
    result = {"type": "function_call_output", "call_id": "c1", "output": "FIRSTRESULT"}
    history = [_u("THETASK"), call, result]
    r = client.post(
        "/v1/responses",
        json={"model": "m", "input": history, "context_management": _threshold(1000)},
    )
    block = r.json()["output"][0]
    assert block["type"] == "compaction"
    second = [
        {**call, "call_id": "c2"},
        {**result, "call_id": "c2", "output": "SECOND"},
    ]
    client.post(
        "/v1/responses", json={"model": "m", "input": [*history, block, *second]}
    )
    sent = json.dumps(convert_to_messages(inner.calls[-1]))
    assert "THETASK" in sent and "FIRSTRESULT" in sent and "SECOND" in sent


def test_responses_keeps_the_newest_results_word_for_word_across_compactions(
    env, monkeypatch
):
    client, inner, summaries = env
    monkeypatch.setattr(
        ctx,
        "_count_tokens",
        lambda _r, msgs, model=None: 5000 if len(msgs) > 2 else 1,
    )
    history = [_u("THETASK")]
    for n in range(3):
        history += [
            {
                "type": "function_call",
                "call_id": f"c{n}",
                "name": "f",
                "arguments": "{}",
            },
            {"type": "function_call_output", "call_id": f"c{n}", "output": f"OUT{n}"},
        ]
        r = client.post(
            "/v1/responses",
            json={
                "model": "m",
                "input": history,
                "context_management": _threshold(1000),
            },
        )
        block = r.json()["output"][0]
        assert block["type"] == "compaction", n
        sent = json.dumps(convert_to_messages(inner.calls[-1]))
        assert "THETASK" in sent and f"> OUT{n}" in sent
        history.append(block)
    assert len(summaries) == 3


@pytest.mark.parametrize("path", ["/v1/responses/compact", "/v1/responses"])
def test_a_picture_given_by_file_id_reaches_the_summary(
    env, monkeypatch, tmp_path, path
):
    """B-515: the summary is made before the response resolves file ids."""
    from yunshu_gateway.files_store import get_store

    monkeypatch.setenv("YUNSHU_FILES_DIR", str(tmp_path / "files"))
    client, summaries = env[0], env[2]
    png = b"\x89PNG\r\n\x1a\n" + b"0" * 32
    meta = get_store().put(
        png, "a.png", purpose="vision", mime_type="image/png", owner="owner"
    )
    content = [
        {"type": "input_text", "text": "look " * 200},
        {"type": "input_image", "file_id": meta["id"]},
    ]
    body = {
        "model": "m",
        "input": [
            {"type": "message", "role": "user", "content": content},
            {"type": "message", "role": "assistant", "content": "seen"},
            {"type": "message", "role": "user", "content": "again"},
        ],
    }
    if path == "/v1/responses":
        body["context_management"] = _threshold(10)
    reply = client.post(path, json=body)
    assert reply.status_code == 200, reply.text
    sent = json.dumps([s["messages"] for s in summaries])
    assert "data:image/png;base64," in sent and '"url": null' not in sent
    missing = dict(
        body,
        input=[
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_image", "file_id": "file-nothing"}],
            }
        ],
    )
    assert client.post(path, json=missing).status_code == 404
