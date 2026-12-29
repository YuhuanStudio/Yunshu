"""Every constraint spelling reaches the same model contract, with its own field name."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from yunshu_engine import capability_contract as cc
from yunshu_gateway import capability_gate
from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
from yunshu_gateway.wire.parsers.completions import CompletionRequest
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
from yunshu_gateway.wire.parsers.responses import ResponsesRequest


def _card(**overrides):
    return SimpleNamespace(
        **{
            "kind": "chat",
            "family": "f",
            "architecture": "A",
            "input_modalities": ["text"],
            "output_modalities": ["text"],
            "structured_output": dict.fromkeys(
                ["json_object", "json_schema", "regex", "choice", "grammar"], True
            ),
            "logprobs": {"supported": True},
            "tools": {},
            "speculative": {},
            "reasoning": {},
            "embeddings": None,
            "prefix_cache": {},
            "context": {},
            "max_output_tokens": 10,
            **overrides,
        }
    )


@pytest.mark.parametrize(
    "extra,field,flag",
    [
        ({"json_schema": {"type": "string"}}, "json_schema", "json_schema"),
        (
            {
                "output_config": {
                    "format": {"type": "json_schema", "schema": {"type": "string"}}
                }
            },
            "output_config.format",
            "json_schema",
        ),
        (
            {"output_format": {"type": "json_schema", "schema": {"type": "string"}}},
            "output_format",
            "json_schema",
        ),
        ({"grammar": {"type": "choice", "choices": ["a"]}}, "grammar", "choice"),
        ({"grammar": {"type": "regex", "pattern": "a"}}, "grammar", "regex"),
    ],
)
def test_messages_native_constraint_alias_obeys_the_model_flag(
    monkeypatch, extra, field, flag
):
    from yunshu_gateway import model_cards

    req = AnthropicMessagesRequest(
        model="m", max_tokens=8, messages=[{"role": "user", "content": "hi"}], **extra
    )
    flags = {**_card().structured_output, flag: False}
    monkeypatch.setattr(
        model_cards, "find_card", lambda *_: _card(structured_output=flags)
    )
    with pytest.raises(HTTPException, match=field):
        capability_gate.enforce_anthropic(object(), req)


def test_responses_grammar_alias_obeys_the_model_flag(monkeypatch):
    from yunshu_gateway import model_cards

    req = ResponsesRequest(
        model="m", input="hi", grammar={"type": "choice", "choices": ["a"]}
    )
    flags = {**_card().structured_output, "choice": False}
    monkeypatch.setattr(
        model_cards, "find_card", lambda *_: _card(structured_output=flags)
    )
    with pytest.raises(HTTPException, match="grammar"):
        capability_gate.enforce_responses(object(), req)


@pytest.mark.parametrize("kind", ["json", "regex", "choice"])
def test_non_cfg_grammar_does_not_need_the_cfg_engine(monkeypatch, kind):
    monkeypatch.setattr(cc, "_llguidance", lambda: False)
    grammar = {
        "type": kind,
        "pattern": "a",
        "choices": ["a"],
        "schema": {"type": "string"},
    }
    assert cc.unsupported(_card(), {"grammar": grammar}) == []


def test_prompt_logprobs_zero_is_still_a_requested_report(monkeypatch):
    from yunshu_gateway import model_cards

    req = CompletionRequest(model="m", prompt="hi", prompt_logprobs=0)
    monkeypatch.setattr(
        model_cards, "find_card", lambda *_: _card(logprobs={"supported": False})
    )
    with pytest.raises(HTTPException, match="prompt_logprobs"):
        capability_gate.enforce_completion(object(), req)


def test_completion_endpoint_rejects_a_non_generating_model(monkeypatch):
    from yunshu_gateway import model_cards

    req = CompletionRequest(model="m", prompt="hi")
    monkeypatch.setattr(model_cards, "find_card", lambda *_: _card(kind="embedding"))
    with pytest.raises(HTTPException, match="does not generate text"):
        capability_gate.enforce_completion(object(), req)


def test_chat_endpoint_rejects_a_non_generating_model(monkeypatch):
    from yunshu_gateway import model_cards
    from yunshu_gateway.routers.chat import _enforce_capability_contract

    req = ChatCompletionRequest(model="m", messages=[{"role": "user", "content": "hi"}])
    monkeypatch.setattr(model_cards, "find_card", lambda *_: _card(kind="embedding"))
    with pytest.raises(HTTPException, match="does not generate text"):
        _enforce_capability_contract(object(), req)


@pytest.mark.parametrize("count", [0, 2])
def test_streaming_chat_refuses_an_unreportable_prompt_score_request(count):
    with pytest.raises(ValueError, match="prompt_logprobs"):
        ChatCompletionRequest(
            model="m",
            messages=[{"role": "user", "content": "hi"}],
            stream=True,
            prompt_logprobs=count,
        )


def test_discovery_names_every_direct_canonical_request_field():
    from dataclasses import fields

    from yunshu_engine.model_card import TEXT_PARAMETERS
    from yunshu_gateway.wire.request import CanonicalRequest

    # The three containers expand to named protocol fields; every other field is direct.
    direct = {f.name for f in fields(CanonicalRequest)} - {
        "json_schema",
        "tool_kwargs",
        "extra",
    }
    assert direct <= set(TEXT_PARAMETERS), direct - set(TEXT_PARAMETERS)


def test_discovery_states_the_prompt_report_and_non_reasoning_policy():
    contract = cc.build_contract(_card())
    assert (
        contract["logprobs"]["prompt"]["routes"]["/v1/chat/completions"]
        == "non-streaming"
    )
    assert contract["reasoning"]["unsupported_policy"] == "accepted without effect"
    assert cc.build_contract(_card(logprobs={"supported": False}))["logprobs"][
        "prompt"
    ] == {
        "supported": False,
        "routes": {},
    }


def test_an_unavailable_output_modality_is_refused_by_its_name():
    [why] = cc.unsupported(_card(), {"modalities": ["text", "video"]})
    assert "modalities" in why and "video" in why


@pytest.mark.parametrize(
    "field", ["output_format", "output_config.format", "text.format"]
)
def test_native_constraint_dialects_refuse_an_unknown_format_type(field):
    with pytest.raises(ValueError, match=field):
        if field == "text.format":
            ResponsesRequest(
                model="m", input="hi", text={"format": {"type": "unimplemented"}}
            )
        else:
            extra = (
                {"output_format": {"type": "unimplemented"}}
                if field == "output_format"
                else {"output_config": {"format": {"type": "unimplemented"}}}
            )
            AnthropicMessagesRequest(
                model="m",
                max_tokens=8,
                messages=[{"role": "user", "content": "hi"}],
                **extra,
            )


def test_empty_native_schema_still_reaches_the_engine():
    from yunshu_gateway.wire.parsers.anthropic import parse
    from yunshu_gateway.wire.request import to_engine_kwargs

    req = AnthropicMessagesRequest(
        model="m",
        max_tokens=8,
        messages=[{"role": "user", "content": "hi"}],
        output_config={"format": {"type": "json_schema", "schema": {}}},
    )
    assert to_engine_kwargs(parse(req, object(), stop=None))["json_schema"] == {}
