"""The canonical request: shared validation, constraint parsing, and one engine keyword set for
every protocol (behaviour, not source text)."""

from __future__ import annotations

import pytest

from yunshu_gateway.wire.parsers import anthropic as p_anthropic
from yunshu_gateway.wire.parsers import completions as p_completions
from yunshu_gateway.wire.parsers import openai_chat as p_chat
from yunshu_gateway.wire.parsers import responses as p_responses
from yunshu_gateway.wire.parsers.anthropic import (
    AnthropicMessage,
    AnthropicMessagesRequest,
)
from yunshu_gateway.wire.parsers.completions import CompletionRequest
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
from yunshu_gateway.wire.parsers.openai_messages import ChatMessage
from yunshu_gateway.wire.parsers.responses import ResponsesRequest
from yunshu_gateway.wire.request import (
    CanonicalRequest,
    RequestError,
    cache_kwargs,
    native_tool_kwargs,
    normalize_logit_bias,
    parse_response_format,
    to_engine_kwargs,
    validate_logit_bias,
)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), 101, -100.5, True, "3"])
def test_logit_bias_value_rejected(bad):
    with pytest.raises(RequestError):
        validate_logit_bias({"50256": bad})


def test_logit_bias_normalised_once():
    assert normalize_logit_bias({"7": 1.5, "x": 2.0}) == {7: 1.5}
    assert normalize_logit_bias({"x": 2.0}) is None
    assert normalize_logit_bias({}) is None


def test_every_protocol_refuses_a_nan_bias_the_same_way():
    """Chat / completions raise at parse (422); Responses and Messages in the handler (400): the
    message is one text everywhere."""
    msgs = []
    for build in (
        lambda: ChatCompletionRequest(
            model="m",
            messages=[ChatMessage(role="user", content="hi")],
            logit_bias={1: float("nan")},
        ),
        lambda: CompletionRequest(model="m", prompt="hi", logit_bias={1: float("nan")}),
    ):
        with pytest.raises(ValueError) as e:
            build()
        msgs.append(str(e.value))
    for fn in (
        lambda: p_responses.parse(
            ResponsesRequest(model="m", input="hi", logit_bias={"1": float("nan")}),
            object(),
        ),
        lambda: p_anthropic.parse(
            AnthropicMessagesRequest(
                model="m",
                max_tokens=8,
                messages=[AnthropicMessage(role="user", content="hi")],
                logit_bias={"1": float("nan")},
            ),
            object(),
            stop=None,
        ),
    ):
        with pytest.raises(RequestError) as e:
            fn()
        msgs.append(str(e.value))
    assert all("logit_bias[1]: must be a finite number" in m for m in msgs), msgs


def test_response_format_forms():
    assert parse_response_format(None) is None
    assert parse_response_format({"type": "text"}) is None
    assert parse_response_format({"type": "json_object"}) == "json_object"
    assert parse_response_format({"type": "json_schema", "json_schema": {}}) == (
        "json_object"
    )
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    out = parse_response_format(
        {"type": "json_schema", "json_schema": {"schema": schema, "strict": True}}
    )
    assert out["additionalProperties"] is False
    choice = {"type": "choice", "choices": ["a", "b"]}
    assert parse_response_format(None, choice) == choice
    assert parse_response_format(None, {"type": "json"}) == "json_object"
    # grammar wins over response_format
    assert parse_response_format({"type": "json_object"}, choice) == choice


def test_response_format_unsupported_construct_is_a_request_error():
    with pytest.raises(RequestError):
        parse_response_format(None, {"type": "regex", "pattern": "(?<=a)b"})


def test_native_tool_kwargs():
    tools = [{"type": "function"}]
    assert native_tool_kwargs(None, "auto", True) == {}
    assert native_tool_kwargs(tools, "auto", True) == {
        "tools": tools,
        "tool_choice": "auto",
        "parallel_tool_calls": True,
    }
    assert native_tool_kwargs(tools, "auto", True, only_when_forced=True) == {
        "tools": tools
    }
    forced = native_tool_kwargs(tools, "required", False, only_when_forced=True)
    assert forced["tool_choice"] == "required"


def test_cache_kwargs_need_the_renderer_contract():
    assert cache_kwargs(object(), a=1) == {}

    class Renderer:
        _runner_input = None

    assert cache_kwargs(Renderer(), a=1) == {"a": 1}


def test_to_engine_kwargs_overrides_and_omits_unset_extras():
    creq = CanonicalRequest(
        max_tokens=5,
        temperature=0.0,
        timeout=3.0,
        json_schema="json_object",
        extra={"lora_adapter": None, "chat_template_kwargs": {"a": 1}},
    )
    kw = to_engine_kwargs(creq, seed=9, cancel_event="c")
    assert kw["max_tokens"] == 5 and kw["temperature"] == 0.0
    assert kw["timeout_seconds"] == 3.0 and kw["json_schema"] == "json_object"
    assert kw["seed"] == 9 and kw["cancel_event"] == "c"
    assert kw["chat_template_kwargs"] == {"a": 1}
    assert "lora_adapter" not in kw and "prompt_logprobs" not in kw


def _chat(**kw):
    return ChatCompletionRequest(
        model="m", messages=[ChatMessage(role="user", content="hi")], **kw
    )


def test_every_protocol_forwards_the_same_sampling_keys():
    """The same sampling values reach the engine under the same names from all four bodies."""
    common = dict(
        temperature=0.3,
        top_p=0.8,
        top_k=7,
        min_p=0.05,
        repetition_penalty=1.1,
        frequency_penalty=0.2,
        presence_penalty=0.1,
        seed=11,
        min_tokens=2,
        ignore_eos=True,
        suppress_tokens=[5],
    )
    chat = to_engine_kwargs(p_chat.parse(_chat(max_tokens=9, **common)))
    comp = to_engine_kwargs(
        p_completions.parse(
            CompletionRequest(model="m", prompt="x", max_tokens=9, **common)
        )
    )
    resp = to_engine_kwargs(
        p_responses.parse(
            ResponsesRequest(model="m", input="x", max_output_tokens=9, **common),
            object(),
        )
    )
    anth = to_engine_kwargs(
        p_anthropic.parse(
            AnthropicMessagesRequest(
                model="m",
                max_tokens=9,
                messages=[AnthropicMessage(role="user", content="x")],
                **common,
            ),
            object(),
            stop=None,
        )
    )
    for name, value in {**common, "max_tokens": 9}.items():
        for out in (chat, comp, resp, anth):
            assert out[name] == value, (name, out)


def test_anthropic_parallel_flag_and_thinking():
    req = AnthropicMessagesRequest(
        model="m",
        max_tokens=2048,
        messages=[AnthropicMessage(role="user", content="x")],
        thinking={"type": "enabled", "budget_tokens": 1024},
        output_config={"effort": "high"},
        tool_choice={"type": "auto", "disable_parallel_tool_use": True},
    )
    req._native_tools = [{"type": "function"}]
    creq = p_anthropic.parse(req, object(), stop=["z"])
    assert creq.enable_thinking is True and creq.thinking_budget == 1024
    assert creq.reasoning_effort == "high" and creq.stop == ["z"]
    assert creq.tool_kwargs["parallel_tool_calls"] is False


def test_chat_stream_refuses_prompt_logprobs_it_cannot_report():
    assert p_chat.parse(_chat(prompt_logprobs=2)).prompt_logprobs == 2
    with pytest.raises(ValueError, match="prompt_logprobs"):
        _chat(prompt_logprobs=2, stream=True)


def _all_four(**common):
    """The same request through each protocol's parser, as the engine keyword set."""
    chat = to_engine_kwargs(p_chat.parse(_chat(max_tokens=9, **common)))
    comp = to_engine_kwargs(
        p_completions.parse(
            CompletionRequest(model="m", prompt="x", max_tokens=9, **common)
        )
    )
    resp = to_engine_kwargs(
        p_responses.parse(
            ResponsesRequest(model="m", input="x", max_output_tokens=9, **common),
            object(),
        )
    )
    anth = to_engine_kwargs(
        p_anthropic.parse(
            AnthropicMessagesRequest(
                model="m",
                max_tokens=9,
                messages=[AnthropicMessage(role="user", content="x")],
                **common,
            ),
            object(),
            stop=common.get("stop"),
        )
    )
    return {"chat": chat, "completions": comp, "responses": resp, "messages": anth}


def test_every_protocol_forwards_logit_bias_stop_and_timeout_identically():
    outs = _all_four(
        logit_bias={"7": 1.5, "11": -2.0},
        stop=["END", "\n\n"],
        stop_token_ids=[3],
        timeout=12.5,
    )
    for proto, kw in outs.items():
        assert kw["logit_bias"] == {7: 1.5, 11: -2.0}, proto
        assert kw["stop"] == ["END", "\n\n"], proto
        assert kw["stop_token_ids"] == [3], proto
        assert kw["timeout_seconds"] == 12.5, proto


def test_every_protocol_leaves_unset_constraints_to_the_engine():
    """Nothing the client did not send may reach the engine as a value: an unset logit_bias / stop / schema /
    tool kwarg stays None or absent, the same in all four protocols."""
    for proto, kw in _all_four().items():
        assert kw["logit_bias"] is None, proto
        assert kw["stop"] is None, proto
        assert kw["timeout_seconds"] is None, proto
        for absent in ("json_schema", "tools", "tool_choice", "prompt_logprobs"):
            assert absent not in kw, (proto, absent)


def test_a_resolved_json_schema_reaches_the_engine_from_every_parser():
    schema = {"type": "object", "properties": {"a": {"type": "string"}}}
    ckw = to_engine_kwargs(p_chat.parse(_chat(max_tokens=3), json_schema=schema))
    okw = to_engine_kwargs(
        p_completions.parse(
            CompletionRequest(model="m", prompt="x", max_tokens=3), json_schema=schema
        )
    )
    rkw = to_engine_kwargs(
        p_responses.parse(
            ResponsesRequest(model="m", input="x", max_output_tokens=3),
            object(),
            json_schema=schema,
        )
    )
    assert ckw["json_schema"] == okw["json_schema"] == rkw["json_schema"] == schema


def test_native_tools_reach_the_engine_per_each_protocols_rule():
    """Chat sends tools and tool_choice whenever the template renders them; Responses and Messages only when the
    choice is forced (the model's own template handles "auto" there)."""
    tools = [{"type": "function", "function": {"name": "f"}}]
    chat = to_engine_kwargs(
        p_chat.parse(_chat(max_tokens=3, tool_choice="auto"), native_tools=tools)
    )
    assert chat["tools"] == tools and chat["tool_choice"] == "auto"
    for forced, expect_choice in (("auto", False), ("required", True)):
        req = ResponsesRequest(
            model="m",
            input="x",
            max_output_tokens=3,
            tool_choice=forced,
            tools=[{"type": "function", "name": "f", "parameters": {}}],
        )
        req._native_tools = tools
        kw = to_engine_kwargs(p_responses.parse(req, object()))
        assert kw["tools"] == tools
        assert ("tool_choice" in kw) is expect_choice, forced


def test_the_cache_fields_follow_the_engine_contract_in_responses_only():
    req = ResponsesRequest(model="m", input="x", prompt_cache_key="k1")

    class Renderer:
        _runner_input = None

    assert (
        to_engine_kwargs(p_responses.parse(req, Renderer()))["prompt_cache_key"] == "k1"
    )
    assert "prompt_cache_key" not in to_engine_kwargs(p_responses.parse(req, object()))
    chat = to_engine_kwargs(p_chat.parse(_chat(max_tokens=3, prompt_cache_key="k2")))
    assert chat["prompt_cache_key"] == "k2"
