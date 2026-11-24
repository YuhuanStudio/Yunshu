"""A forced tool_choice is a guarantee: always constrained by the tool grammar.

OpenAI (required / named) and Anthropic (any / tool) both promise a tool call. Found by the M3
sweep: a small model answered a forced choice with prose when only auto was guided; auto is now
unguided and a forced choice always guided. Usage reports what the client sent (the server's own prefill is not
counted), and /v1/completions text agrees between stream and non-stream.
"""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine import tool_call_grammar as tcg
from yunshu_gateway import usage_shapes
from yunshu_gateway.routers import anthropic, completions
from yunshu_gateway.routers.chat import _append_tool_prefill
from yunshu_gateway.wire.request import native_tool_kwargs


def _req(choice, tools=True):
    return SimpleNamespace(
        tool_choice=choice,
        parallel_tool_calls=False,
        _native_tools=[{"type": "function"}] if tools else None,
    )


def test_is_forced():
    for c in (
        "required",
        "any",
        {"type": "any"},
        {"type": "tool", "name": "x"},
        {"type": "function", "function": {"name": "x"}},
        {"name": "x"},
    ):
        assert tcg.is_forced(c), c
    for c in (None, "auto", "none", {"type": "auto"}, {"type": "none"}):
        assert not tcg.is_forced(c), c


def _native(req):
    return native_tool_kwargs(
        getattr(req, "_native_tools", None),
        req.tool_choice,
        req.parallel_tool_calls,
        only_when_forced=True,
    )


def test_responses_forced_native_without_flag():
    kw = _native(_req("required"))
    assert kw["tool_choice"] == "required" and kw["parallel_tool_calls"] is False
    named = {"type": "function", "name": "get_weather"}
    assert _native(_req(named))["tool_choice"] == named
    assert _native(_req("auto")) == {"tools": [{"type": "function"}]}
    assert _native(_req("required", tools=False)) == {}


def test_messages_forced_without_flag():
    assert anthropic._forced_by_grammar({"type": "any"})
    assert anthropic._forced_by_grammar({"type": "tool", "name": "x"})
    assert not anthropic._forced_by_grammar({"type": "auto"})
    assert not anthropic._forced_by_grammar(None)


def test_usage_excludes_server_prefill():
    class Tok:
        def encode(self, text, add_special_tokens=True):
            return text.split()

    ctx_token = usage_shapes._PREFILL_TOKENS.set(0)
    try:
        eng = SimpleNamespace(_tokenizer=Tok())
        msgs = _append_tool_prefill(
            [{"role": "user", "content": "hi"}], "<tool_call> \n", eng
        )
        assert msgs[-1]["content"].startswith("<tool_call>")
        assert usage_shapes.openai_usage(10, 5)["prompt_tokens"] == 9
        assert usage_shapes.responses_usage(10, 5)["input_tokens"] == 9
        assert anthropic._anthropic_cache_usage(10, 0)[0] == 9
    finally:
        usage_shapes._PREFILL_TOKENS.reset(ctx_token)
    assert usage_shapes.openai_usage(10, 5)["prompt_tokens"] == 10


def test_completions_untag_reasoning():
    f = completions._untag_reasoning
    assert f("<think>why</think>answer", 3) == "whyanswer"
    assert f("<think>cut off", 3) == "cut off"
    assert f("<think>literal</think>x", 0) == "<think>literal</think>x"
    assert f("plain", 3) == "plain"
