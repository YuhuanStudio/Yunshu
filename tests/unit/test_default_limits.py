"""Defaults for output length, thinking and request size, each tied to its source
(yunshu_engine.output_limits): omitted caps are the model limit, not a magic 32768."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from yunshu_engine import output_limits as ol
from yunshu_engine import settings
from yunshu_gateway import token_budget
from yunshu_gateway.routers.anthropic import (
    AnthropicMessagesRequest,
)
from yunshu_gateway.routers.chat import ChatCompletionRequest
from yunshu_gateway.routers.completions import CompletionRequest
from yunshu_gateway.routers.responses import ResponsesRequest
from yunshu_gateway.wire.parsers.anthropic import thinking_switches

U = [{"role": "user", "content": "hi"}]


def test_omitted_output_cap_is_the_model_limit():
    assert ol.MODEL_MAX_OUTPUT_TOKENS == 262144  # Qwen3.8 card, thinking
    assert settings.get("YUNSHU_DEFAULT_MAX_TOKENS") == 0
    c = ChatCompletionRequest(model="m", messages=U)
    assert c.effective_max_tokens() == 262144 and c.max_tokens_source() == "model_limit"
    r = ResponsesRequest(model="m", input="x")
    assert r.max_output_tokens == 262144


def test_operator_cap_lowers_only_the_default(monkeypatch):
    monkeypatch.setenv("YUNSHU_DEFAULT_MAX_TOKENS", "4096")
    c = ChatCompletionRequest(model="m", messages=U)
    assert c.effective_max_tokens() == 4096 and c.max_tokens_source() == "operator_cap"
    explicit = ChatCompletionRequest(model="m", messages=U, max_tokens=100000)
    assert explicit.effective_max_tokens() == 100000
    assert explicit.max_tokens_source() == "request"
    assert (
        ChatCompletionRequest(
            model="m", messages=U, max_completion_tokens=5
        ).max_tokens_source()
        == "request"
    )


def test_completions_legacy_default_is_16():
    assert CompletionRequest(model="m", prompt="x").max_tokens == 16


def test_budget_reports_the_default_and_its_source():
    b = token_budget.plan(1048576, 1000, 262144, source="model_limit")
    assert b is not None and not b.clamped and b.max_tokens_granted == 262144
    assert b.report()["max_tokens_source"] == "model_limit"
    assert "clamped_by" not in b.report()
    small = token_budget.plan(32768, 30000, 262144, source="model_limit")
    assert small.max_tokens_granted == 2768 and small.report()["clamped_by"] == (
        "context_window"
    )


def test_thinking_budget_accepts_the_model_thinking_limit():
    for cls, kw in [
        (ChatCompletionRequest, dict(messages=U)),
        (ResponsesRequest, dict(input="x")),
        (CompletionRequest, dict(prompt="x")),
    ]:
        assert cls(model="m", thinking_budget=262144, **kw).thinking_budget == 262144
        with pytest.raises(ValidationError):
            cls(model="m", thinking_budget=262145, **kw)


def test_reasoning_effort_is_never_a_token_cap():
    """User 2026-11-09: reasoning_effort goes to the model's template; no invented ladder."""
    assert not hasattr(ol, "effort_budget") and not hasattr(
        ol, "EFFORT_THINKING_BUDGET"
    )


def test_effort_none_and_minimal_turn_thinking_off():
    for eff in ("none", "minimal", "NONE"):
        c = ChatCompletionRequest(model="m", messages=U, reasoning_effort=eff)
        assert c.enable_thinking is False and c.reasoning_effort is None
        r = ResponsesRequest(model="m", input="x", reasoning={"effort": eff})
        assert r.enable_thinking is False and r.reasoning_effort is None
    c = ChatCompletionRequest(model="m", messages=U, reasoning_effort="high")
    assert c.enable_thinking is None and c.reasoning_effort == "high"
    # an explicit enable_thinking wins
    assert ol.fold_effort(True, "none") == (True, None)


def test_normalize_effort_has_no_none_rung():
    from yunshu_engine.model_card import normalize_effort

    assert normalize_effort("none", ["low", "medium", "xhigh"]) != "low"


def test_anthropic_absent_thinking_is_disabled():
    def req(**kw):
        return AnthropicMessagesRequest(model="m", messages=U, max_tokens=8192, **kw)

    assert thinking_switches(req()) == (False, None)
    assert thinking_switches(req(thinking={"type": "adaptive"})) == (None, None)
    assert thinking_switches(
        req(thinking={"type": "enabled", "budget_tokens": 5000})
    ) == (True, 5000)
    assert thinking_switches(req(thinking={"type": "disabled"})) == (False, None)


def test_anthropic_max_tokens_is_required():
    with pytest.raises(ValidationError):
        AnthropicMessagesRequest(model="m", messages=U)


def test_request_size_default_is_32_mib():
    assert settings.get("YUNSHU_MAX_REQUEST_SIZE") == 32 * 1024 * 1024


def test_sampling_mode_follows_effort_none_and_absent_anthropic_thinking():
    from types import SimpleNamespace

    from yunshu_gateway.sampling_defaults import request_mode

    for eff in ("none", "minimal"):
        # not yet folded by a validator: the resolver folds it itself
        req = SimpleNamespace(reasoning_effort=eff, enable_thinking=None)
        assert request_mode(req, None) == ("non_thinking", "request")
        folded = ChatCompletionRequest(model="m", messages=U, reasoning_effort=eff)
        assert request_mode(folded, None) == ("non_thinking", "request")
    a = AnthropicMessagesRequest(model="m", messages=U, max_tokens=64)
    assert request_mode(a, None) == ("non_thinking", "request")
    adaptive = AnthropicMessagesRequest(
        model="m", messages=U, max_tokens=64, thinking={"type": "adaptive"}
    )
    assert request_mode(adaptive, None)[1] == "model_default"
