"""typical-p / mirostat / DRY request fields: bounds, null-means-unset, the Ollama option names, and what the
canonical request hands the engine on every protocol."""

from __future__ import annotations

import pydantic
import pytest

from yunshu_gateway.routers.ollama import _sampling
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
from yunshu_gateway.wire.request import SAMPLER_EXTRA_FIELDS, to_engine_kwargs

FIELDS = {
    "typical_p": 0.7,
    "mirostat": 2,
    "mirostat_tau": 3.0,
    "mirostat_eta": 0.2,
    "dry_multiplier": 0.8,
    "dry_base": 2.0,
    "dry_allowed_length": 3,
    "dry_sequence_breakers": ["\n", "."],
}


def _builders():
    return {
        "chat": lambda **kw: ChatCompletionRequest(
            model="m", messages=[ChatMessage(role="user", content="hi")], **kw
        ),
        "completions": lambda **kw: CompletionRequest(model="m", prompt="hi", **kw),
        "responses": lambda **kw: ResponsesRequest(model="m", input="hi", **kw),
        "messages": lambda **kw: AnthropicMessagesRequest(
            model="m",
            max_tokens=8,
            messages=[AnthropicMessage(role="user", content="hi")],
            **kw,
        ),
    }


def _parse(route, req):
    if route == "chat":
        return p_chat.parse(req)
    if route == "completions":
        return p_completions.parse(req)
    if route == "responses":
        return p_responses.parse(req, None)
    return p_anthropic.parse(req, None, stop=None)


@pytest.mark.parametrize("route", ["chat", "completions", "responses", "messages"])
def test_the_fields_reach_the_engine_keywords_on_every_protocol(route):
    creq = _parse(route, _builders()[route](**FIELDS))
    kw = to_engine_kwargs(creq)
    assert {k: kw[k] for k in SAMPLER_EXTRA_FIELDS} == FIELDS


@pytest.mark.parametrize("route", ["chat", "completions", "responses", "messages"])
def test_unset_fields_stay_unset(route):
    kw = to_engine_kwargs(_parse(route, _builders()[route]()))
    assert {k: kw[k] for k in SAMPLER_EXTRA_FIELDS} == dict.fromkeys(
        SAMPLER_EXTRA_FIELDS
    )


@pytest.mark.parametrize("route", ["chat", "completions", "responses", "messages"])
def test_null_means_unset(route):
    req = _builders()[route](**dict.fromkeys(SAMPLER_EXTRA_FIELDS))
    assert all(getattr(req, k) is None for k in SAMPLER_EXTRA_FIELDS)


@pytest.mark.parametrize("route", ["chat", "completions", "responses", "messages"])
@pytest.mark.parametrize(
    "bad",
    [
        {"typical_p": 0.0},
        {"typical_p": 1.5},
        {"mirostat": 1},
        {"mirostat": 3},
        {"mirostat_tau": 0.0},
        {"mirostat_eta": -0.1},
        {"dry_multiplier": -1.0},
        {"dry_base": 0.5},
        {"dry_allowed_length": 0},
        {"dry_sequence_breakers": [1]},
    ],
)
def test_out_of_range_values_are_a_validation_error(route, bad):
    with pytest.raises(pydantic.ValidationError):
        _builders()[route](**bad)


def test_an_empty_breaker_list_is_kept_as_no_breakers():
    req = _builders()["chat"](dry_multiplier=1.0, dry_sequence_breakers=[])
    assert to_engine_kwargs(p_chat.parse(req))["dry_sequence_breakers"] == []


def test_ollama_options_map_onto_the_same_fields():
    out = _sampling(
        {"typical_p": 0.5, "mirostat": 2, "mirostat_tau": 4.0, "mirostat_eta": 0.3},
        None,
        {},
    )
    assert (
        out["typical_p"],
        out["mirostat"],
        out["mirostat_tau"],
        out["mirostat_eta"],
    ) == (
        0.5,
        2,
        4.0,
        0.3,
    )
    assert "mirostat" not in _sampling({}, None, {})


def test_gemini_generation_config_carries_the_extra_samplers():
    from yunshu_gateway.wire.parsers import gemini as p_gemini

    body = {
        "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        "generationConfig": {
            "typicalP": 0.9,
            "mirostat": 2,
            "mirostat_tau": 4.0,
            "dryMultiplier": 0.8,
            "dryAllowedLength": 3,
            "drySequenceBreakers": ["\n"],
        },
    }
    out, _ = p_gemini.to_chat_body(body, model="m", stream=False)
    assert out["typical_p"] == 0.9 and out["mirostat"] == 2
    assert out["mirostat_tau"] == 4.0 and out["dry_multiplier"] == 0.8
    assert out["dry_allowed_length"] == 3 and out["dry_sequence_breakers"] == ["\n"]
    assert "dry_base" not in out and "mirostat_eta" not in out
    plain, _ = p_gemini.to_chat_body(
        {"contents": body["contents"], "generationConfig": {"topK": 5}},
        model="m",
        stream=False,
    )
    assert not set(SAMPLER_EXTRA_FIELDS) & set(plain)
    ChatCompletionRequest(**out)  # the chat route accepts the result


def test_realtime_session_update_validates_and_stores_the_extra_samplers():
    from yunshu_gateway.realtime.session_config import SessionConfig

    s = SessionConfig()
    assert all(getattr(s, k) is None for k in SessionConfig.EXTRA_SAMPLERS)
    changed = s.update({"typical_p": 0.8, "mirostat": 2, "dry_multiplier": 1.0})
    assert sorted(changed) == ["dry_multiplier", "mirostat", "typical_p"]
    assert s.typical_p == 0.8 and s.mirostat == 2
    s.update(
        {"typical_p": 0.0, "mirostat": 1, "dry_base": "x", "dry_allowed_length": 0}
    )
    assert {f for f, _ in s.last_errors} == {
        "typical_p",
        "mirostat",
        "dry_base",
        "dry_allowed_length",
    }
    assert s.typical_p == 0.8  # refused values leave the session unchanged
    assert s.update({"typical_p": None}) == ["typical_p"] and s.typical_p is None
