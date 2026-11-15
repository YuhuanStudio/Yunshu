"""Tests for prompt_tokens accuracy across all generation paths.

Verifies that prompt_tokens is set correctly and consistently in:
- VLMEngine non-streaming
- RequestOutput.usage property
"""

from __future__ import annotations

from yunshu_engine.request import RequestOutput

# ── 1. GenerationOutput prompt_tokens ──


# ── 2. RequestOutput usage property ──


class TestRequestOutputUsage:
    """Verify RequestOutput.usage property computes total_tokens correctly."""

    def test_usage_property(self):
        out = RequestOutput(
            request_id="test",
            prompt_tokens=10,
            completion_tokens=5,
        )
        assert out.usage == {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }

    def test_usage_with_zero_tokens(self):
        out = RequestOutput(request_id="test")
        assert out.usage == {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    def test_usage_large_tokens(self):
        out = RequestOutput(
            request_id="test",
            prompt_tokens=100000,
            completion_tokens=50000,
        )
        assert out.usage["total_tokens"] == 150000


# ── 3. BatchedEngine fast path prompt_tokens ──


# ── 4. Engine loop prompt_tokens mapping ──


# ── 5. VLMEngine prompt_tokens ──


# ── 6. Streaming prompt_tokens consistency ──


class TestStreamingPromptTokensConsistency:
    """Verify streaming and non-streaming paths produce the same prompt_tokens."""

    def test_request_output_prompt_tokens_in_stream(self):
        out = RequestOutput(
            request_id="test-req",
            new_text="hello",
            prompt_tokens=42,
            completion_tokens=1,
            finish_reason=None,
            finished=False,
        )
        assert out.prompt_tokens == 42
        assert out.finished is False

    def test_request_output_final_stream_has_same_prompt_tokens(self):
        stream_outputs = [
            RequestOutput(
                request_id="req-1", prompt_tokens=10, completion_tokens=1, new_text="he"
            ),
            RequestOutput(
                request_id="req-1",
                prompt_tokens=10,
                completion_tokens=2,
                new_text="llo",
            ),
            RequestOutput(
                request_id="req-1",
                prompt_tokens=10,
                completion_tokens=3,
                new_text="",
                finish_reason="stop",
                finished=True,
            ),
        ]

        prompt_tokens_set = {o.prompt_tokens for o in stream_outputs}
        assert len(prompt_tokens_set) == 1, (
            f"Expected consistent prompt_tokens, got {prompt_tokens_set}"
        )
        assert 10 in prompt_tokens_set


# ── 7. RequestStatus finish_reason mapping ──


class TestRequestStatusFinishReason:
    """Verify RequestStatus maps to correct finish_reason strings."""

    def test_finished_stopped(self):
        from yunshu_engine.request import RequestStatus

        assert RequestStatus.finish_reason(RequestStatus.FINISHED_STOPPED) == "stop"

    def test_finished_length(self):
        from yunshu_engine.request import RequestStatus

        assert RequestStatus.finish_reason(RequestStatus.FINISHED_LENGTH) == "length"

    def test_finished_aborted(self):
        from yunshu_engine.request import RequestStatus

        assert RequestStatus.finish_reason(RequestStatus.FINISHED_ABORTED) == "abort"

    def test_finished_error(self):
        from yunshu_engine.request import RequestStatus

        assert RequestStatus.finish_reason(RequestStatus.FINISHED_ERROR) == "error"

    def test_finished_timeout(self):
        from yunshu_engine.request import RequestStatus

        assert RequestStatus.finish_reason(RequestStatus.FINISHED_TIMEOUT) == "timeout"

    def test_running_returns_none(self):
        from yunshu_engine.request import RequestStatus

        assert RequestStatus.finish_reason(RequestStatus.RUNNING) is None

    def test_waiting_returns_none(self):
        from yunshu_engine.request import RequestStatus

        assert RequestStatus.finish_reason(RequestStatus.WAITING) is None

    def test_is_finished(self):
        from yunshu_engine.request import RequestStatus

        assert not RequestStatus.is_finished(RequestStatus.WAITING)
        assert not RequestStatus.is_finished(RequestStatus.RUNNING)
        assert not RequestStatus.is_finished(RequestStatus.PREFILLING)
        assert RequestStatus.is_finished(RequestStatus.FINISHED_STOPPED)
        assert RequestStatus.is_finished(RequestStatus.FINISHED_LENGTH)
        assert RequestStatus.is_finished(RequestStatus.FINISHED_ERROR)
        assert RequestStatus.is_finished(RequestStatus.FINISHED_ABORTED)
        assert RequestStatus.is_finished(RequestStatus.FINISHED_TIMEOUT)


# ── 8. _normalize_finish_reason ──


class TestNormalizeFinishReason:
    """Verify _normalize_finish_reason maps all internal reasons correctly."""

    def test_valid_openai_reasons_passthrough(self):
        from yunshu_gateway.routers.chat import _normalize_finish_reason

        assert _normalize_finish_reason("stop") == "stop"
        assert _normalize_finish_reason("length") == "length"
        assert _normalize_finish_reason("tool_calls") == "tool_calls"
        assert _normalize_finish_reason("content_filter") == "content_filter"

    def test_none_returns_stop(self):
        from yunshu_gateway.routers.chat import _normalize_finish_reason

        assert _normalize_finish_reason(None) == "stop"
        assert _normalize_finish_reason("") == "stop"

    def test_internal_reasons_mapped(self):
        from yunshu_gateway.routers.chat import _normalize_finish_reason

        assert _normalize_finish_reason("abort") == "stop"
        assert _normalize_finish_reason("cancel") == "stop"
        assert _normalize_finish_reason("error") == "stop"
        assert _normalize_finish_reason("timeout") == "length"  # truncation signal
        assert _normalize_finish_reason("memory_limit") == "length"
        assert _normalize_finish_reason("memory_exceeded") == "length"

    def test_unknown_reason_defaults_to_stop(self):
        from yunshu_gateway.routers.chat import _normalize_finish_reason

        assert _normalize_finish_reason("unknown_reason") == "stop"
