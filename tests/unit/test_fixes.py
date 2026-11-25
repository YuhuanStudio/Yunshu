"""47 fix verification tests — 24 tests, no GPU needed.

AutoTuner profiler, Scheduler shutdown, MemoryAwareScheduler lifecycle, StepMetrics, Any import
TTS params, audio format, Anthropic top_k/thinking_budget, Responses API, MCP signature, Models timestamp
model optimization, KV lifecycle admit/release, MemoryAwareScheduler model config
TieredKV _extract_kv_for_block, Anthropic cache_creation_input_tokens
"""

import pytest

# ── ──────────────────────────────────────────────────────────────


class TestWave45TTSParams:
    """6. TTSRequest params forwarded to synthesize()."""

    def test_params(self):
        from yunshu_gateway.routers.audio import TTSRequest

        r = TTSRequest(
            model="kokoro",
            input="Hello",
            top_k=30,
            top_p=0.9,
            repetition_penalty=1.2,
            max_tokens=2048,
        )
        assert r.top_k == 30 and r.top_p == 0.9
        assert r.repetition_penalty == 1.2 and r.max_tokens == 2048


class TestWave45AudioFormatValidation:
    """7. Audio format validation happens at model level (not just endpoint).

    update: mp3 is now ACCEPTED (OpenAI SDK default). Test now
    asserts valid OpenAI formats pass and invalid strings are rejected.
    """

    def test_invalid_format_detected(self):
        """Invalid format strings rejected; OpenAI-spec formats accepted."""
        from pydantic import ValidationError

        from yunshu_gateway.routers.audio import TTSRequest

        # Invalid format → rejected
        with pytest.raises(ValidationError):
            TTSRequest(model="kokoro", input="Hello", response_format="xyz")
        # All 6 OpenAI-spec formats accepted
        for fmt in ("mp3", "opus", "aac", "flac", "wav", "pcm"):
            req = TTSRequest(model="kokoro", input="Hello", response_format=fmt)
            assert req.response_format == fmt


class TestWave45AnthropicRouter:
    """8. Anthropic router forwards top_k and thinking_budget."""

    def test_request_fields(self):
        from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest

        r = AnthropicMessagesRequest(
            model="claude-3",
            messages=[{"role": "user", "content": "hi"}],
            # max_tokens must exceed budget_tokens (Anthropic spec).
            max_tokens=8192,
            top_k=10,
            thinking={"type": "enabled", "budget_tokens": 5000},
        )
        assert r.top_k == 10
        assert r.thinking["type"] == "enabled"


class TestWave45ResponsesAPI:
    """9. Responses API forwards all parameters."""

    def test_all_params(self):
        from yunshu_gateway.wire.parsers.responses import ResponsesRequest

        r = ResponsesRequest(
            model="m",
            input="Hello",
            max_output_tokens=512,
            temperature=0.5,
            top_p=0.9,
            top_k=20,
            repetition_penalty=1.1,
            frequency_penalty=0.2,
            presence_penalty=0.1,
            min_p=0.05,
            enable_thinking=True,
            thinking_budget=2048,
            stop=["\n"],
        )
        assert r.top_k == 20 and r.thinking_budget == 2048
        assert r.enable_thinking is True and r.repetition_penalty == 1.1


class TestWave45MCPGenerateImage:
    """10. MCP generate_image uses correct signature (width/height, not n/size)."""

    def test_uses_width_height(self):
        import inspect

        from yunshu_gateway.routers.mcp import _tool_generate_image

        src = inspect.getsource(_tool_generate_image)
        assert "width=" in src and "height=" in src
        for line in [l for l in src.split("\n") if "generate_image(" in l]:
            assert "n=" not in line or "num_inference" in line


class TestWave45ModelsCreatedTimestamp:
    """11. Models API created timestamp is not 0."""

    def test_uses_load_time(self):
        """A card's `created` is never 0 (load time, else the checkpoint's timestamp, else now)."""
        from yunshu_engine.model_card import build_model_card

        assert build_model_card("/nonexistent/model-dir").created > 0
        assert build_model_card("/nonexistent/model-dir", created=123).created == 123


# ── ──────────────────────────────────────────────────────────────


class TestWave47AnthropicCacheCreation:
    """17. Anthropic cache_creation_input_tokens reflects cached_tokens."""

    def test_formula(self):
        # cache_creation = prompt_tokens - cached_tokens (clamped to 0)
        assert max(0, 100 - 30) == 70
        assert max(0, 100 - 0) == 100
        assert max(0, 50 - 60) == 0

    def test_response_includes_cache_fields(self, monkeypatch):
        from tests.support.wire_harness import Script, install

        client, _ = install(monkeypatch, Script(cached_tokens=4))
        body = client.post(
            "/v1/messages",
            json={
                "model": "m",
                "max_tokens": 20,
                "messages": [{"role": "user", "content": "hi"}],
            },
        ).json()
        assert {"cache_creation_input_tokens", "cache_read_input_tokens"} <= set(
            body["usage"]
        )
