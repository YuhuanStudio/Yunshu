"""R26: invariants every dialect keeps whatever the engine reports (details inside totals,
prompt split adds up, stream usage exact when asked, n choices billed once for the prompt)."""

from __future__ import annotations

import pytest

from tests.support.wire_clients import DIALECTS, Clients, run
from tests.support.wire_harness import Script, install

USER = [{"role": "user", "content": "hi"}]


def _serve(monkeypatch, **script):
    c, eng = install(monkeypatch, Script(**script))
    return Clients(c), eng


def test_reasoning_and_cached_never_exceed_their_totals(monkeypatch):
    # An engine that over-reports its details (cached > prompt, reasoning > completion).
    pieces = [
        ("<think>", "reasoning"),
        ("x", "reasoning"),
        ("</think>", "reasoning"),
        "a",
    ]
    cl, _ = _serve(monkeypatch, pieces=pieces, prompt_tokens=5, cached_tokens=50)
    for d in DIALECTS:
        for stream in (False, True):
            o = run(cl, d, stream=stream, max_tokens=2)
            assert (o.cached or 0) <= (o.prompt or 0), (d, stream, o.cached, o.prompt)
            assert (o.reasoning or 0) <= (o.completion or 0), (d, stream)


def test_anthropic_prompt_split_adds_up(monkeypatch):
    cl, _ = _serve(monkeypatch, pieces=["a", "b"], prompt_tokens=11, cached_tokens=6)
    for stream in (False, True):
        o = run(cl, "messages", stream=stream)
        assert o.prompt == 11 and o.cached == 6, (stream, o.prompt, o.cached)


def test_anthropic_message_delta_restates_the_prompt_split(monkeypatch):
    cl, _ = _serve(monkeypatch, pieces=["a", "b"], prompt_tokens=11, cached_tokens=6)
    o = run(cl, "messages", stream=True)
    d = o.delta_usage
    assert (
        d.input_tokens,
        d.cache_read_input_tokens,
        d.cache_creation_input_tokens,
    ) == (5, 6, 0)
    assert d.output_tokens == 2


def test_stream_usage_is_optional_and_exact_when_asked(monkeypatch):
    cl, _ = _serve(monkeypatch, pieces=["a", "b", "c"], prompt_tokens=4)
    for d in ("chat", "completions"):
        on = run(cl, d, stream=True, include_usage=True)
        off = run(cl, d, stream=True, include_usage=False)
        assert on.events[-1] == "usage" and "usage" not in off.events, d
        assert (on.prompt, on.completion) == (4, 3)
        assert off.completion is None


def test_n_choices_bill_the_prompt_once_and_sum_the_completions(monkeypatch):
    cl, _ = _serve(monkeypatch, pieces=["a", "b", "c"], prompt_tokens=4)
    r = cl.oa.chat.completions.create(model="m", messages=USER, n=2)
    assert len(r.choices) == 2
    assert (r.usage.prompt_tokens, r.usage.completion_tokens) == (4, 6)
    assert r.usage.total_tokens == 10
    r = cl.oa.completions.create(model="m", prompt="hi", n=2)
    assert (r.usage.prompt_tokens, r.usage.completion_tokens) == (4, 6)


def test_thinking_controls_reach_the_engine_the_same_way(monkeypatch):
    cl, eng = _serve(monkeypatch, pieces=["a"])
    cl.oa.chat.completions.create(
        model="m",
        messages=USER,
        extra_body={"thinking_budget": 77, "enable_thinking": True},
    )
    cl.an.messages.create(
        model="m",
        max_tokens=200,
        messages=USER,
        thinking={"type": "enabled", "budget_tokens": 77},
    )
    cl.oa.responses.create(
        model="m",
        input="hi",
        extra_body={"thinking_budget": 77, "enable_thinking": True},
    )
    budgets = [c.get("thinking_budget") for c in eng.calls]
    assert budgets == [77, 77, 77], budgets
    assert all(c.get("enable_thinking") for c in eng.calls)


def test_zero_max_tokens_reports_the_prompt_and_no_output(monkeypatch):
    # /v1/completions takes max_tokens=0 (echo-only scoring); chat answers 400 like OpenAI
    cl, eng = _serve(monkeypatch, pieces=["a", "b"], prompt_tokens=4)
    r = cl.oa.completions.create(model="m", prompt="hi", max_tokens=0)
    assert r.usage.completion_tokens == 0
    assert r.usage.total_tokens == r.usage.prompt_tokens
    assert r.choices[0].finish_reason == "length"
    assert not eng.calls, "max_tokens=0 must not generate"


def test_non_positive_max_tokens_is_a_400_on_every_api_but_completions(monkeypatch):
    import openai

    cl, eng = _serve(monkeypatch, pieces=["a", "b"], prompt_tokens=4)
    for create in (
        lambda: cl.oa.chat.completions.create(model="m", messages=USER, max_tokens=0),
        lambda: cl.oa.chat.completions.create(
            model="m", messages=USER, max_completion_tokens=0
        ),
        lambda: cl.oa.responses.create(model="m", input="hi", max_output_tokens=0),
    ):
        try:
            create()
        except openai.BadRequestError:
            continue
        raise AssertionError("expected a 400")
    import anthropic

    try:
        cl.an.messages.create(model="m", messages=USER, max_tokens=0)
    except anthropic.BadRequestError:
        pass
    else:
        raise AssertionError("expected a 400")
    assert not eng.calls


def test_completions_singleton_prompt_array_equals_the_string(monkeypatch):
    # mlxcel 212f31e4: ["hello"] is handled exactly like "hello", streaming or not
    cl, _ = _serve(monkeypatch, pieces=["a", "b"], prompt_tokens=4)
    one = cl.oa.completions.create(model="m", prompt="hello", max_tokens=4)
    arr = cl.oa.completions.create(model="m", prompt=["hello"], max_tokens=4)
    assert [c.text for c in arr.choices] == [c.text for c in one.choices] == ["ab"]
    assert arr.usage.prompt_tokens == one.usage.prompt_tokens
    s = cl.oa.completions.create(model="m", prompt=["hello"], max_tokens=4, stream=True)
    assert "".join(c.choices[0].text for c in s if c.choices) == "ab"


def test_n_choices_stream_usage_equals_non_stream_and_the_shared_merge(monkeypatch):
    from yunshu_gateway.wire.encoders.chat import merge_choice_usage, usage_numbers_of

    assert merge_choice_usage([(4, 3, 1, 2), (4, 3, 2, 0)]) == (4, 6, 3, 2)
    assert usage_numbers_of(
        {
            "prompt_tokens": 4,
            "completion_tokens": 3,
            "completion_tokens_details": {"reasoning_tokens": 1},
            "prompt_tokens_details": {"cached_tokens": 2},
        }
    ) == (4, 3, 1, 2)
    cl, _ = _serve(monkeypatch, pieces=["a", "b", "c"], prompt_tokens=4)
    r = cl.oa.chat.completions.create(model="m", messages=USER, n=2)
    chunks = list(
        cl.oa.chat.completions.create(
            model="m",
            messages=USER,
            n=2,
            stream=True,
            stream_options={"include_usage": True},
        )
    )
    u = chunks[-1].usage
    assert (
        (u.prompt_tokens, u.completion_tokens)
        == (
            r.usage.prompt_tokens,
            r.usage.completion_tokens,
        )
        == (4, 6)
    )


@pytest.mark.parametrize(
    "tier",
    [
        None,
        "auto",
        "default",
        "flex",
        "scale",
        "priority",
        "fast",
        "standard",
        "on_demand",
        "performance",
        "",
    ],
)
@pytest.mark.parametrize("stream", [False, True])
def test_chat_reports_actual_tier_and_usage_details(monkeypatch, tier, stream):
    import json

    client, _ = install(
        monkeypatch, Script(pieces=["hello"], prompt_tokens=7, cached_tokens=3)
    )
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "m",
            "messages": USER,
            "service_tier": tier,
            "stream": stream,
            **({"stream_options": {"include_usage": True}} if stream else {}),
        },
    )
    assert r.status_code == 200, r.text
    frames = (
        [
            json.loads(line[6:])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        if stream
        else [r.json()]
    )
    assert all(f["service_tier"] == "default" for f in frames)
    if tier in ("standard", "on_demand", "performance", ""):
        assert "service_tier" in frames[-1]["x_yunshu"]["ignored_fields"]
        if not stream:
            assert "service_tier" in r.headers["x-yunshu-ignored-fields"]
    usage = frames[-1]["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == 3
    assert usage["completion_tokens_details"]["reasoning_tokens"] == 0
    assert usage["total_tokens"] == 8


@pytest.mark.parametrize("stream", [False, True])
def test_zero_token_completions_have_usage_details_even_in_sse(monkeypatch, stream):
    import json

    client, eng = install(monkeypatch, Script())
    r = client.post(
        "/v1/completions",
        json={
            "model": "m",
            "prompt": "hi",
            "max_tokens": 0,
            "echo": True,
            "stream": stream,
            **({"stream_options": {"include_usage": True}} if stream else {}),
        },
    )
    assert r.status_code == 200, r.text
    frames = (
        [
            json.loads(line[6:])
            for line in r.text.splitlines()
            if line.startswith("data: ") and line != "data: [DONE]"
        ]
        if stream
        else [r.json()]
    )
    assert frames[0]["choices"][0]["text"] == "hi"
    assert frames[-1]["usage"]["prompt_tokens_details"] == {"cached_tokens": 0}
    assert frames[-1]["usage"]["completion_tokens_details"] == {"reasoning_tokens": 0}
    assert not eng.calls
    if stream:
        assert r.headers["content-type"].startswith("text/event-stream")
        assert frames[-1]["choices"] == []
        assert r.text.rstrip().endswith("data: [DONE]")
