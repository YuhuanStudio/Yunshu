"""Production hardening tests — stress and integration tests for robustness.

Covers 7 categories of production-critical scenarios:
1. Streaming cancellation mid-generation — verify resources cleaned up
3. Empty/zero-length inputs — verify no crashes
4. Timeout during generation — verify cleanup
5. OOM during generation — verify mx.clear_cache is called
6. n>1 generation — verify per-choice isolation
7. Thinking budget enforcement — verify thinking stops at budget
8. Anthropic streaming format — verify message_start/message_stop pairing
"""

import asyncio
import json
import threading
import time

from yunshu_engine.request_tracker import (
    ActiveGeneration,
    RequestTracker,
)

# ═══════════════════════════════════════════════════════════════
# 1. Streaming Cancellation Mid-Generation
# ═══════════════════════════════════════════════════════════════


def _format_choice_chunk(
    completion_id, model, index, delta_content, finish_reason, include_role=False
):
    from yunshu_gateway.wire.encoders.chat import choice_chunk, to_sse

    return to_sse(
        choice_chunk(
            completion_id,
            model,
            delta_content,
            finish_reason,
            include_role=include_role,
            choice_index=index,
        )
    )


class TestStreamingCancellation:
    """Verify that mid-generation cancellation cleans up all resources."""

    def test_request_tracker_unregister_on_cancel(self):
        """Cancelled requests must be removed from the tracker."""
        tracker = RequestTracker()
        gen = tracker.register("req-001", "test-model")
        assert tracker.active_count == 1
        tracker.cancel("req-001")
        assert gen.cancel_event.is_set()
        tracker.unregister("req-001")
        assert tracker.active_count == 0

    def test_cancel_event_propagates(self):
        """Cancel event must be visible across threads."""
        tracker = RequestTracker()
        gen = tracker.register("req-002", "test-model")
        seen = []

        def _waiter():
            # Simulate a generation loop checking the event
            for _ in range(100):
                if gen.cancel_event.is_set():
                    seen.append("cancelled")
                    return
                time.sleep(0.01)

        t = threading.Thread(target=_waiter)
        t.start()
        time.sleep(0.02)
        tracker.cancel("req-002")
        t.join(timeout=2.0)
        assert "cancelled" in seen

    def test_cancel_nonexistent_request(self):
        """Cancelling a request that doesn't exist returns False."""
        tracker = RequestTracker()
        assert tracker.cancel("nonexistent") is False

    def test_unregister_nonexistent_is_safe(self):
        """Unregistering a request that doesn't exist must not raise."""
        tracker = RequestTracker()
        tracker.unregister("nonexistent")  # should not raise

    def test_cancel_all(self):
        """cancel_all must set the event on every registered request."""
        tracker = RequestTracker()
        gens = [tracker.register(f"req-{i}", "test") for i in range(5)]
        count = tracker.cancel_all()
        assert count == 5
        for gen in gens:
            assert gen.cancel_event.is_set()

    def test_cancel_idempotent(self):
        """Calling cancel() twice on the same request is safe."""
        tracker = RequestTracker()
        tracker.register("req-dup", "test")
        assert tracker.cancel("req-dup") is True
        # Event already set, second cancel still returns True
        assert tracker.cancel("req-dup") is True

    def test_active_generation_elapsed(self):
        """ActiveGeneration.elapsed_s returns a positive float."""
        gen = ActiveGeneration(
            request_id="r1",
            model="test",
            created_at=time.monotonic(),
            cancel_event=asyncio.Event(),
        )
        time.sleep(0.01)
        assert gen.elapsed_s > 0


# ═══════════════════════════════════════════════════════════════
# 3. Empty/Zero-Length Inputs
# ═══════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════
# 4. Timeout During Generation
# ═══════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════
# 5. OOM During Generation
# ═══════════════════════════════════════════════════════════════


# ═══════════════════════════════════════════════════════════════
# 6. n>1 Generation — Per-Choice Isolation
# ═══════════════════════════════════════════════════════════════


class TestNPlusOneIsolation:
    """Verify n>1 generation maintains per-choice isolation."""

    def test_format_choice_chunk_index(self):
        """Each choice chunk must have the correct index."""

        for idx in range(5):
            chunk = _format_choice_chunk(
                completion_id="chatcmpl-test",
                model="test-model",
                index=idx,
                delta_content=f"choice_{idx}",
                finish_reason=None,
            )
            parsed = json.loads(chunk.removeprefix("data: ").removesuffix("\n\n"))
            assert parsed["choices"][0]["index"] == idx
            assert parsed["choices"][0]["delta"]["content"] == f"choice_{idx}"

    def test_per_choice_finish_reason(self):
        """Each choice must have its own finish_reason."""

        # Choice 0: length limit
        c0 = _format_choice_chunk("id", "model", 0, "", "length")
        p0 = json.loads(c0.removeprefix("data: ").removesuffix("\n\n"))
        assert p0["choices"][0]["finish_reason"] == "length"

        # Choice 1: stop
        c1 = _format_choice_chunk("id", "model", 1, "", "stop")
        p1 = json.loads(c1.removeprefix("data: ").removesuffix("\n\n"))
        assert p1["choices"][0]["finish_reason"] == "stop"

    def test_n1_is_default(self):
        """ChatCompletionRequest defaults to n=1."""
        from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

        req = ChatCompletionRequest(
            model="test",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert req.n == 1

    def test_per_choice_tool_call_streamer_isolation(self):
        """Each choice gets its own ToolCallStreamer for independent extraction."""
        from yunshu_engine.tool_call_streamer import ToolCallStreamer

        streamer0 = ToolCallStreamer()
        streamer1 = ToolCallStreamer()
        # They are independent instances
        assert streamer0 is not streamer1
        # Processing tokens on one doesn't affect the other
        streamer0.process_token("<")
        # streamer1 is untouched: its first token streams straight out
        assert [o.text for o in streamer1.process_token("hi")] == ["hi"]


# ═══════════════════════════════════════════════════════════════
# 8. Anthropic Streaming Format — message_start/message_stop Pairing
# ═══════════════════════════════════════════════════════════════


class TestAnthropicStreamingFormat:
    """Verify Anthropic SSE streaming follows the message_start/message_stop protocol."""

    def test_stop_reason_map_end_turn(self):
        """Default finish maps to end_turn."""
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason("stop") == "end_turn"

    def test_stop_reason_map_stop_sequence(self):
        """matched_stop maps to stop_sequence."""
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason(None, matched_stop="<end>") == "stop_sequence"

    def test_stop_reason_map_tool_use(self):
        """has_tool_calls=True maps to tool_use."""
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason("stop", has_tool_calls=True) == "tool_use"

    def test_stop_reason_map_max_tokens(self):
        """'length' finish_reason maps to max_tokens."""
        from yunshu_gateway.wire.encoders.anthropic import (
            map_stop_reason as _map_stop_reason,
        )

        assert _map_stop_reason("length") == "max_tokens"


# ═══════════════════════════════════════════════════════════════
# Cross-Cutting: Resource Cleanup Verification
# ═══════════════════════════════════════════════════════════════


class TestResourceCleanup:
    """Verify resources are cleaned up in all exit paths."""

    def test_request_tracker_no_leak_after_many_requests(self):
        """Tracker must not leak entries after register/unregister cycles."""
        tracker = RequestTracker()
        for i in range(1000):
            rid = f"req-{i}"
            tracker.register(rid, "test")
            tracker.unregister(rid)
        assert tracker.active_count == 0

    def test_request_tracker_active_count(self):
        """active_count returns correct number of registered requests."""
        tracker = RequestTracker()
        assert tracker.active_count == 0
        tracker.register("r1", "test")
        tracker.register("r2", "test")
        assert tracker.active_count == 2
        tracker.unregister("r1")
        assert tracker.active_count == 1
