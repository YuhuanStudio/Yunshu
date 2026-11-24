"""The canonical request: shared validation, constraint parsing, and one engine keyword set for
every protocol (behaviour, not source text)."""

from __future__ import annotations

import pytest

from yunshu_gateway.routers.anthropic import AnthropicMessage, AnthropicMessagesRequest
from yunshu_gateway.routers.chat import ChatCompletionRequest, ChatMessage
from yunshu_gateway.routers.completions import CompletionRequest
from yunshu_gateway.routers.responses import ResponsesRequest
from yunshu_gateway.wire.parsers import anthropic as p_anthropic
from yunshu_gateway.wire.parsers import completions as p_completions
from yunshu_gateway.wire.parsers import openai_chat as p_chat
from yunshu_gateway.wire.parsers import responses as p_responses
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


def test_chat_stream_carries_no_prompt_logprobs():
    assert p_chat.parse(_chat(prompt_logprobs=2)).prompt_logprobs == 2
    assert p_chat.parse(_chat(prompt_logprobs=2, stream=True)).prompt_logprobs is None
