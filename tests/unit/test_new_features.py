"""Tests for new oMLX-replicated features: streaming, thinking, tools, memory."""

import pytest

from yunshu_gateway.streaming import (
    _KEEPALIVE_SENTINEL,
    _safe_anext,
    extract_thinking,
    format_openai_non_stream,
)


class TestExtractThinking:
    def test_no_thinking(self):
        thinking, content = extract_thinking("Hello world")
        assert thinking == ""
        assert content == "Hello world"

    def test_with_thinking(self):
        text = "<think/>reasoning here</think/>actual answer"
        thinking, content = extract_thinking(text)
        assert thinking == "reasoning here"
        assert content == "actual answer"

    def test_empty_thinking(self):
        thinking, content = extract_thinking("<think/></think/>answer")
        assert thinking == ""
        assert content == "answer"

    def test_thinking_only(self):
        thinking, content = extract_thinking("<think/>reasoning</think/>")
        assert thinking == "reasoning"
        assert content == ""

    def test_empty_input(self):
        thinking, content = extract_thinking("")
        assert thinking == ""
        assert content == ""

    def test_multiple_blocks(self):
        text = "<think/>first</think/>mid<think/>second</think/>end"
        thinking, content = extract_thinking(text)
        assert "first" in thinking and "second" in thinking
        assert "mid" in content and "end" in content


class TestFormatNonStreamWithTools:
    def test_with_tool_calls(self):
        result = format_openai_non_stream(
            completion_id="test",
            model="m",
            content="",
            prompt_tokens=10,
            completion_tokens=5,
            tool_calls=[{"name": "f", "arguments": '{"a":1}'}],
        )
        assert result["choices"][0]["finish_reason"] == "tool_calls"
        assert len(result["choices"][0]["message"]["tool_calls"]) == 1


class TestProcessMemoryEnforcer:
    def test_enforcer_status(self):
        from yunshu_engine.process_memory_enforcer import ProcessMemoryEnforcer

        status = ProcessMemoryEnforcer(
            model_manager=None, max_bytes=8 * 1024**3
        ).get_status()
        assert status["enabled"] is False


class TestSafeAnext:
    async def _aiter(self, items):
        for i in items:
            yield i

    @pytest.mark.asyncio
    async def test_yields_items(self):
        ait = self._aiter([1, 2, 3]).__aiter__()
        assert await _safe_anext(ait) == 1
        assert await _safe_anext(ait) == 2
        assert await _safe_anext(ait) == 3
        assert await _safe_anext(ait) is _KEEPALIVE_SENTINEL

    @pytest.mark.asyncio
    async def test_empty(self):
        assert await _safe_anext(self._aiter([]).__aiter__()) is _KEEPALIVE_SENTINEL


class TestContextWindowValidation:
    def test_validate_ok(self):
        from yunshu_gateway.streaming import validate_context_window

        validate_context_window(100, None, None)  # no crash

    def test_max_context_window_reads_mlx_args_not_tokenizer(self):
        """mlx-lm Model stores config in .args, not .config. The
        resolver must return the model's real window (32768), not the HF
        tokenizer's inflated model_max_length (131072)."""
        from yunshu_gateway.streaming import get_max_context_window

        class _Args:
            max_position_embeddings = 32768

        class _Model:
            args = _Args()

        class _Tok:
            model_max_length = 131072

        class _Eng:
            _model = _Model()
            _tokenizer = _Tok()

        assert get_max_context_window("m", _Eng()) == 32768

    def test_max_context_window_vlm_config_dict(self):
        from yunshu_gateway.streaming import get_max_context_window

        class _Eng:
            _model = object()
            _tokenizer = None
            _config = {"text_config": {"max_position_embeddings": 16384}}

        assert get_max_context_window("vlm", _Eng()) == 16384

    def test_max_context_window_tokenizer_fallback(self):
        from yunshu_gateway.streaming import get_max_context_window

        class _Tok:
            model_max_length = 8192

        class _Eng:
            _model = object()
            _tokenizer = _Tok()

        assert get_max_context_window("m", _Eng()) == 8192

    def test_engine_resolve_model_max_ctx(self):
        """the engine-side context resolver (used by the fast-path
        max_tokens clamp) must read mlx-lm's .args.max_position_embeddings, not
        only the bare max_seq_len the old code checked (dead for Qwen/Llama)."""
        from yunshu_engine.engine_policy import _resolve_model_max_ctx

        class _Args:
            max_position_embeddings = 32768

        class _MLXModel:
            args = _Args()

        assert _resolve_model_max_ctx(_MLXModel()) == 32768

        class _M2:
            max_seq_len = 8192

        assert _resolve_model_max_ctx(_M2()) == 8192
        assert _resolve_model_max_ctx(object()) == 0  # unknown → no clamp

    def test_extract_messages_none(self):
        from yunshu_gateway.wire.parsers.openai_messages import (
            ChatMessage,
            extract_messages,
        )

        assert (
            extract_messages([ChatMessage(role="user", content=None)])[0]["content"]
            == ""
        )

    def test_extract_messages_string(self):
        from yunshu_gateway.wire.parsers.openai_messages import (
            ChatMessage,
            extract_messages,
        )

        assert (
            extract_messages([ChatMessage(role="user", content="hi")])[0]["content"]
            == "hi"
        )
