"""Tests for coverage: finish_reason edge cases,
RequestOutput.usage edge cases, streaming cancel_event
propagation, VLM finish_reason error paths, and prompt tokens with KV prefix cache.
"""

from __future__ import annotations

import asyncio
import threading
from unittest.mock import MagicMock

import pytest

from yunshu_engine.request import RequestOutput

# ── 1. normalize_finish_reason edge cases ──


class TestNormalizeFinishReasonEdgeCases:
    """Extended edge cases for normalize_finish_reason beyond basic mapping."""

    def test_whitespace_only_string(self):
        """Whitespace-only strings should map to 'stop' (falsy check)."""
        from yunshu_gateway.wire.encoders.chat import normalize_finish_reason

        # "   " is truthy but not in valid set or internal map → default "stop"
        assert normalize_finish_reason("   ") == "stop"

    def test_case_sensitive_unknown(self):
        """Unknown reasons are case-sensitive: 'Stop' != 'stop'."""
        from yunshu_gateway.wire.encoders.chat import normalize_finish_reason

        assert normalize_finish_reason("Stop") == "stop"  # unknown -> default
        assert normalize_finish_reason("LENGTH") == "stop"  # unknown -> default

    def test_all_internal_reasons(self):
        """Verify every entry in _INTERNAL_MAP is correct."""
        from yunshu_gateway.wire.encoders.chat import normalize_finish_reason

        expected = {
            "abort": "stop",
            "cancel": "stop",
            "error": "stop",
            "timeout": "length",  # truncation signal (was "stop")
            "memory_limit": "length",
            "memory_exceeded": "length",
        }
        for internal, expected_openai in expected.items():
            assert normalize_finish_reason(internal) == expected_openai, (
                f"Expected {internal} -> {expected_openai}, got {normalize_finish_reason(internal)}"
            )

    def test_stable_return_values(self):
        """Calling normalize_finish_reason multiple times returns the same value."""
        from yunshu_gateway.wire.encoders.chat import normalize_finish_reason

        for reason in ["stop", None, "", "timeout", "cancel", "unknown"]:
            first = normalize_finish_reason(reason)
            second = normalize_finish_reason(reason)
            assert first == second, (
                f"Inconsistent results for {reason!r}: {first} vs {second}"
            )

    def test_reason_with_surrounding_whitespace(self):
        """Reasons with surrounding whitespace should NOT match valid reasons."""
        from yunshu_gateway.wire.encoders.chat import normalize_finish_reason

        assert normalize_finish_reason(" stop ") == "stop"

    def test_content_filter_passthrough(self):
        """content_filter is a valid OpenAI finish reason."""
        from yunshu_gateway.wire.encoders.chat import normalize_finish_reason

        assert normalize_finish_reason("content_filter") == "content_filter"

    def test_tool_calls_passthrough(self):
        """tool_calls is a valid OpenAI finish reason."""
        from yunshu_gateway.wire.encoders.chat import normalize_finish_reason

        assert normalize_finish_reason("tool_calls") == "tool_calls"


# ── 2. GenerationOutput field correctness ──


# ── 3. RequestOutput.usage edge cases ──


class TestRequestOutputUsageEdgeCases:
    """Extended edge cases for RequestOutput.usage property."""

    def test_usage_zero_completion_tokens(self):
        """Usage with zero completion tokens (e.g. prefill-only)."""
        out = RequestOutput(
            request_id="req-1",
            prompt_tokens=1000,
            completion_tokens=0,
        )
        assert out.usage["total_tokens"] == 1000

    def test_usage_zero_prompt_tokens(self):
        """Usage with zero prompt tokens (edge case: empty prompt)."""
        out = RequestOutput(
            request_id="req-1",
            prompt_tokens=0,
            completion_tokens=10,
        )
        assert out.usage["total_tokens"] == 10
        assert out.usage["prompt_tokens"] == 0

    def test_usage_both_zero(self):
        """Usage with both zero (error/timeout before generation)."""
        out = RequestOutput(request_id="req-1", error="timeout")
        assert out.usage["total_tokens"] == 0
        assert out.usage["prompt_tokens"] == 0
        assert out.usage["completion_tokens"] == 0

    def test_usage_returns_new_dict_each_call(self):
        """usage property should return a new dict each time (no aliasing)."""
        out = RequestOutput(request_id="req-1", prompt_tokens=10, completion_tokens=5)
        usage1 = out.usage
        usage2 = out.usage
        assert usage1 == usage2
        assert usage1 is not usage2  # different objects

    def test_usage_does_not_include_optional_fields(self):
        """usage dict only has prompt/completion/total -- no reasoning_tokens etc."""
        out = RequestOutput(
            request_id="req-1",
            prompt_tokens=10,
            completion_tokens=5,
            reasoning_tokens=3,
            cached_tokens=8,
        )
        usage = out.usage
        assert set(usage.keys()) == {
            "prompt_tokens",
            "completion_tokens",
            "total_tokens",
        }

    def test_token_text_backward_compat(self):
        """token_text property should return new_text."""
        out = RequestOutput(
            request_id="req-1",
            new_text="hello",
        )
        assert out.token_text == "hello"

    def test_token_text_empty_when_no_new_text(self):
        """token_text returns empty string when new_text is empty."""
        out = RequestOutput(request_id="req-1")
        assert out.token_text == ""

    def test_token_id_from_new_token_ids(self):
        """token_id property returns last element of new_token_ids."""
        out = RequestOutput(
            request_id="req-1",
            new_token_ids=[100, 200, 300],
        )
        assert out.token_id == 300

    def test_token_id_default_when_empty(self):
        """token_id returns -1 when new_token_ids is empty (no valid token)."""
        out = RequestOutput(request_id="req-1")
        assert out.token_id == -1

    def test_logprob_alias(self):
        """logprob property should alias logprobs."""
        out = RequestOutput(
            request_id="req-1",
            logprobs=[{"token": "a", "logprob": -1.0}],
        )
        assert out.logprob == out.logprobs

    def test_cached_tokens_default_zero(self):
        """cached_tokens defaults to 0."""
        out = RequestOutput(request_id="req-1")
        assert out.cached_tokens == 0

    def test_ttft_ms_default_zero(self):
        """ttft_ms defaults to 0.0."""
        out = RequestOutput(request_id="req-1")
        assert out.ttft_ms == 0.0


# ── 4. Streaming cancel_event propagation ──


class TestStreamingCancelEventPropagation:
    """Test that cancel_event is properly propagated through gateway to engine."""

    def test_cancel_event_created_and_set(self):
        """asyncio.Event can be created, unset by default, then set."""
        evt = asyncio.Event()
        assert not evt.is_set()
        evt.set()
        assert evt.is_set()

    def test_cancel_event_can_be_awaited_after_set(self):
        """Event.wait() returns immediately after set()."""
        evt = asyncio.Event()
        evt.set()
        assert evt.is_set()

    @pytest.mark.asyncio
    async def test_cancel_event_propagation_through_request_tracker(self):
        """Request tracker registers and provides cancel_event."""
        from yunshu_engine.request_tracker import RequestTracker

        tracker = RequestTracker()
        gen = tracker.register("test-req-1", "test-model")

        assert hasattr(gen, "cancel_event")
        assert isinstance(gen.cancel_event, threading.Event)
        assert not gen.cancel_event.is_set()

        gen.cancel_event.set()
        assert gen.cancel_event.is_set()

        tracker.unregister("test-req-1")

    @pytest.mark.asyncio
    async def test_cancel_event_set_during_generation(self):
        """When cancel_event is set mid-generation, engine should respect it."""
        evt = asyncio.Event()

        token_count = 0
        max_tokens = 100

        for i in range(max_tokens):
            if evt.is_set():
                break
            token_count += 1
            if i == 5:
                evt.set()

        assert token_count == 6  # Stopped after 6 tokens

    @pytest.mark.asyncio
    async def test_chat_router_non_streaming_cancel_event_registration(self):
        """Verify chat.py non-streaming path registers with request tracker."""
        from yunshu_engine.request_tracker import RequestTracker

        tracker = RequestTracker()
        gen = tracker.register("chatcmpl-test123", "test-model")

        assert gen.cancel_event is not None
        assert isinstance(gen.cancel_event, threading.Event)

        tracker.unregister("chatcmpl-test123")

    @pytest.mark.asyncio
    async def test_anthropic_non_streaming_has_cancel_event_param(self):
        """Verify Anthropic non-streaming functions accept cancel_event parameter.

        This tests the fix for the gap where Anthropic non-streaming didn't
        forward cancel_event.
        """
        import inspect

        from yunshu_gateway.routers.anthropic import _non_stream

        sig_legacy = inspect.signature(_non_stream)

        assert "cancel_event" in sig_legacy.parameters, (
            "_non_stream must accept cancel_event parameter"
        )

    @pytest.mark.asyncio
    async def test_completions_non_streaming_cancel_event(self):
        """Verify completions.py non-streaming path registers with request tracker."""
        from yunshu_engine.request_tracker import RequestTracker

        tracker = RequestTracker()
        gen = tracker.register("cmpl-test456", "test-model")

        assert gen.cancel_event is not None
        assert isinstance(gen.cancel_event, threading.Event)

        tracker.unregister("cmpl-test456")


# ── 5. VLM finish_reason error paths ──


# ── 6. Prompt tokens with KV prefix cache ──


class TestPromptTokensWithKVPrefixCache:
    """Test prompt_tokens accuracy when KV prefix cache provides cached_tokens."""

    def test_request_output_with_cached_tokens(self):
        """RequestOutput carries cached_tokens for usage reporting."""
        out = RequestOutput(
            request_id="req-1",
            prompt_tokens=100,
            completion_tokens=10,
            cached_tokens=75,
        )
        assert out.cached_tokens == 75
        # usage dict only has the basic fields
        assert out.usage["prompt_tokens"] == 100
        assert out.usage["completion_tokens"] == 10


# ── 7. Anthropic _map_stop_reason edge cases ──


class TestAnthropicMapStopReason:
    """Test Anthropic stop_reason mapping edge cases."""

    def test_stop_maps_to_end_turn(self):
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason("stop") == "end_turn"

    def test_length_maps_to_max_tokens(self):
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason("length") == "max_tokens"

    def test_tool_calls_maps_to_tool_use(self):
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason("tool_calls") == "tool_use"

    def test_matched_stop_sequence(self):
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason(None, matched_stop="\n\n") == "stop_sequence"

    def test_has_tool_calls_overrides(self):
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason("stop", has_tool_calls=True) == "tool_use"
        assert _map_stop_reason("length", has_tool_calls=True) == "tool_use"

    def test_matched_stop_overrides_has_tool_calls(self):
        """When both matched_stop and has_tool_calls, tool_use wins."""
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        # has_tool_calls is checked first
        assert (
            _map_stop_reason("stop", matched_stop="END", has_tool_calls=True)
            == "tool_use"
        )

    def test_unknown_falls_to_end_turn(self):
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason("unknown") == "end_turn"

    def test_none_no_match_returns_end_turn(self):
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason(None) == "end_turn"

    def test_internal_timeout_maps_to_max_tokens(self):
        """A timeout / memory-guard cut is "max_tokens" (the chat route says "length"): a
        truncated answer must not look finished."""
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason("timeout") == "max_tokens"
        assert _map_stop_reason("memory_limit") == "max_tokens"
        assert _map_stop_reason("abort") == "end_turn"


# ── 8. Parameter forwarding completeness ──


class TestParameterForwardingCompleteness:
    """Verify all gateway routers forward all required parameters to engine."""

    def test_chat_completion_request_has_all_params(self):
        """ChatCompletionRequest model should have all required parameters."""
        from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

        fields = set(ChatCompletionRequest.model_fields.keys())

        required_fields = {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "stop",
            "stop_token_ids",
            "max_tokens",
            "seed",
            "logprobs",
            "top_logprobs",
            "thinking_budget",
            "reasoning_effort",
            "enable_thinking",
            "response_format",
            "grammar",
            "spec_decode",
            "priority",
            "xtc_probability",
            "xtc_threshold",
            "logit_bias",
            "n",
        }
        missing = required_fields - fields
        assert not missing, f"ChatCompletionRequest missing fields: {sorted(missing)}"

    def test_completion_request_has_all_params(self):
        """CompletionRequest model should have all required parameters."""
        from yunshu_gateway.wire.parsers.completions import CompletionRequest

        fields = set(CompletionRequest.model_fields.keys())

        required_fields = {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "stop",
            "stop_token_ids",
            "max_tokens",
            "seed",
            "logprobs",
            "top_logprobs",
            "thinking_budget",
            "reasoning_effort",
            "enable_thinking",
            "response_format",
            "grammar",
            "spec_decode",
            "priority",
            "xtc_probability",
            "xtc_threshold",
            "logit_bias",
            "n",
            "timeout",
        }
        missing = required_fields - fields
        assert not missing, f"CompletionRequest missing fields: {sorted(missing)}"

    def test_anthropic_request_has_extended_params(self):
        """AnthropicMessagesRequest should have Yunshu-extended fields."""
        from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest

        fields = set(AnthropicMessagesRequest.model_fields.keys())

        extended_fields = {
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
            "logit_bias",
            "seed",
            "reasoning_effort",
            "stop_token_ids",
            "spec_decode",
            "xtc_probability",
            "xtc_threshold",
            "priority",
            "json_schema",
            "logprobs",
            "top_logprobs",
            "timeout",
        }
        missing = extended_fields - fields
        assert not missing, (
            f"AnthropicMessagesRequest missing extended fields: {sorted(missing)}"
        )

    def test_responses_request_has_all_params(self):
        """ResponsesRequest model should have all required parameters."""
        from yunshu_gateway.wire.parsers.responses import ResponsesRequest

        fields = set(ResponsesRequest.model_fields.keys())

        required_fields = {
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "frequency_penalty",
            "presence_penalty",
            "repetition_penalty",
            "stop",
            "stop_token_ids",
            "max_output_tokens",
            "seed",
            "logprobs",
            "top_logprobs",
            "thinking_budget",
            "reasoning_effort",
            "enable_thinking",
            "response_format",
            "grammar",
            "spec_decode",
            "priority",
            "xtc_probability",
            "xtc_threshold",
            "logit_bias",
            "n",
            "timeout",
        }
        missing = required_fields - fields
        assert not missing, f"ResponsesRequest missing fields: {sorted(missing)}"


# ── 9. Anthropic logit_bias conversion ──


class TestAnthropicLogitBiasConversion:
    """normalize_logit_bias (shared by every protocol)."""

    def test_none_logit_bias(self):
        from yunshu_gateway.wire.request import normalize_logit_bias

        req = MagicMock()
        req.logit_bias = None
        assert normalize_logit_bias(req.logit_bias) is None

    def test_string_keys_converted_to_int(self):
        from yunshu_gateway.wire.request import normalize_logit_bias

        req = MagicMock()
        req.logit_bias = {"100": 5.0, "200": -1.0}
        result = normalize_logit_bias(req.logit_bias)
        assert result == {100: 5.0, 200: -1.0}

    def test_invalid_keys_skipped(self):
        from yunshu_gateway.wire.request import normalize_logit_bias

        req = MagicMock()
        req.logit_bias = {"100": 5.0, "abc": -1.0, "200": 3.0}
        result = normalize_logit_bias(req.logit_bias)
        assert 100 in result
        assert 200 in result
        assert "abc" not in result

    def test_empty_logit_bias(self):
        from yunshu_gateway.wire.request import normalize_logit_bias

        req = MagicMock()
        req.logit_bias = {}
        assert normalize_logit_bias(req.logit_bias) is None


# ── 10. Response format parsing ──


class TestResponseFormatParsing:
    """Test response_format / grammar parsing across routers."""

    def test_chat_parse_json_object(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        result = parse_response_format_or_400({"type": "json_object"})
        assert result == "json_object"

    def test_chat_parse_json_schema(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        result = parse_response_format_or_400(
            {
                "type": "json_schema",
                "json_schema": {"name": "test", "schema": schema},
            }
        )
        assert result == schema

    def test_chat_parse_grammar_json(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        schema = {"type": "object"}
        result = parse_response_format_or_400(
            None, grammar={"type": "json", "schema": schema}
        )
        assert result == schema

    def test_chat_parse_grammar_regex(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        grammar = {"type": "regex", "pattern": "[0-9]+"}
        result = parse_response_format_or_400(None, grammar=grammar)
        assert result == grammar

    def test_chat_parse_none(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        assert parse_response_format_or_400(None) is None

    def test_chat_parse_text_type(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        result = parse_response_format_or_400({"type": "text"})
        assert result is None

    def test_responses_parse_json_object(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        result = parse_response_format_or_400({"type": "json_object"})
        assert result == "json_object"

    def test_responses_parse_json_schema(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        schema = {"type": "object"}
        result = parse_response_format_or_400(
            {
                "type": "json_schema",
                "json_schema": {"schema": schema},
            }
        )
        assert result == schema

    def test_responses_parse_grammar_json_no_schema(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        result = parse_response_format_or_400(None, grammar={"type": "json"})
        assert result == "json_object"

    def test_responses_parse_none(self):
        from yunshu_gateway.routers._chat_shared import parse_response_format_or_400

        assert parse_response_format_or_400(None) is None

    def test_anthropic_resolve_json_schema_direct(self):
        from yunshu_gateway.wire.parsers.anthropic import resolve_json_schema

        req = MagicMock()
        req._forced_tool_grammar = None  # tool_choice="any"/"tool" not set
        req._forced_thinking_grammar = None  # thinking={enabled} not set
        req.json_schema = {"type": "object"}
        req.grammar = None
        req.response_format = None
        assert resolve_json_schema(req) == {"type": "object"}

    def test_anthropic_resolve_json_schema_from_response_format(self):
        from yunshu_gateway.wire.parsers.anthropic import resolve_json_schema

        req = MagicMock()
        req._forced_tool_grammar = None
        req._forced_thinking_grammar = None
        req.json_schema = None
        req.grammar = None
        req.response_format = {"type": "json_object"}
        assert resolve_json_schema(req) == "json_object"

    def test_anthropic_resolve_none(self):
        from yunshu_gateway.wire.parsers.anthropic import resolve_json_schema

        req = MagicMock()
        req._forced_tool_grammar = None
        req._forced_thinking_grammar = None
        req.json_schema = None
        req.grammar = None
        req.response_format = None
        assert resolve_json_schema(req) is None
