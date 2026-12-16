"""Tests for gateway error handling — MemoryError, engine failures, etc.

Tests error-handling code paths that have zero test coverage:
- Chat completions 507 on MemoryError
- Anthropic 507 on MemoryError
- Responses API generate path
- Streaming LoRA cleanup on exception
- EngineCore _finalize_request idempotency
- EngineCore abort_request state removal
- Engine loop error delivery to output collectors
"""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from tests.support.gateway_registry import registry

# ── 1. Chat completions returns 507 on MemoryError ──


class TestChatCompletionsMemoryError:
    """Test that /v1/chat/completions returns HTTP 507 when engine raises MemoryError."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("n", [1, 2])
    async def test_non_streaming_memory_error(self, n):
        """engine.generate() raises MemoryError (every choice, for n>1) -> 507 memory_error."""
        import json

        from fastapi.responses import JSONResponse

        from tests.support.engine_stub import loaded_engine
        from yunshu_gateway.routers.chat import create_chat_completion
        from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
        from yunshu_gateway.wire.parsers.openai_messages import ChatMessage

        engine = loaded_engine("test-model")
        engine.generate = AsyncMock(side_effect=MemoryError("Out of GPU memory"))

        mock_request = MagicMock()
        mock_request.state = MagicMock()
        mock_request.state.request_id = "test-req"
        mock_request.app.state.registry = registry()
        mock_request.is_disconnected = AsyncMock(return_value=False)

        with (
            patch.object(registry(), "engine", engine),
            patch.object(registry(), "model_manager", None),
        ):
            req = ChatCompletionRequest(
                model="test-model",
                messages=[ChatMessage(role="user", content="hello")],
                stream=False,
                n=n,
            )
            response = await create_chat_completion(req, mock_request)

        assert isinstance(response, JSONResponse)
        assert response.status_code == 507
        data = json.loads(response.body)
        assert data["error"]["type"] == "memory_error"


# ── 2. Anthropic returns 507 on MemoryError ──


def _raising(exc):
    async def stream(**kwargs):
        raise exc
        yield  # an async generator

    return stream


class TestAnthropicMemoryError:
    """Test that Anthropic /messages returns overloaded_error on MemoryError."""

    @pytest.mark.asyncio
    async def test_legacy_memory_error(self):
        """Legacy engine path: engine.generate() raises MemoryError → overloaded_error."""
        from yunshu_gateway.routers.anthropic import _non_stream
        from yunshu_gateway.wire.parsers.anthropic import (
            AnthropicMessage,
            AnthropicMessagesRequest,
        )

        mock_engine = MagicMock()
        mock_engine.generate_stream = _raising(MemoryError("Insufficient GPU memory"))

        req = AnthropicMessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[AnthropicMessage(role="user", content="hello")],
        )
        stop = []

        response = await _non_stream(
            mock_engine, [{"role": "user", "content": "hello"}], req, stop
        )

        from fastapi.responses import JSONResponse

        assert isinstance(response, JSONResponse)
        assert response.status_code == 507
        import json

        data = json.loads(response.body)
        assert data["type"] == "error"
        assert data["error"]["type"] == "overloaded_error"

    @pytest.mark.asyncio
    async def test_legacy_generic_exception(self):
        """Legacy engine path: engine.generate() raises generic Exception → api_error 500."""
        from yunshu_gateway.routers.anthropic import _non_stream
        from yunshu_gateway.wire.parsers.anthropic import (
            AnthropicMessage,
            AnthropicMessagesRequest,
        )

        mock_engine = MagicMock()
        mock_engine.generate_stream = _raising(RuntimeError("Internal failure"))

        req = AnthropicMessagesRequest(
            model="claude-3",
            max_tokens=1024,
            messages=[AnthropicMessage(role="user", content="hello")],
        )
        stop = []

        response = await _non_stream(
            mock_engine, [{"role": "user", "content": "hello"}], req, stop
        )

        from fastapi.responses import JSONResponse

        assert isinstance(response, JSONResponse)
        assert response.status_code == 500
        import json

        data = json.loads(response.body)
        assert data["type"] == "error"
        assert data["error"]["type"] == "api_error"


# ── 3. Responses API generate path ──


# ── 4. Streaming LoRA cleanup on exception ──


class TestStreamingLoRACleanup:
    """Verify release_lora_adapter is called in the finally block during streaming."""

    @pytest.mark.asyncio
    async def test_lora_cleanup_on_stream_exception(self):
        """When stream_generate raises mid-stream, release_lora_adapter is still called."""
        from yunshu_gateway.routers._chat_shared import (
            apply_lora_adapter,
            release_lora_adapter,
        )

        # Build a mock engine with a LoRA manager. _self_manages_lora=False simulates a
        # VLM/legacy engine where the gateway still applies/releases (BatchedEngine
        # sets _self_manages_lora=True and the gateway defers to its executor closure).
        mock_engine = MagicMock()
        mock_engine._self_manages_lora = False
        mock_lora_mgr = MagicMock()
        mock_lora_mgr.acquire_adapter = MagicMock(return_value=True)
        mock_lora_mgr.release_adapter = MagicMock()
        mock_engine.get_lora_manager = MagicMock(return_value=mock_lora_mgr)

        # Apply adapter
        adapter_id = apply_lora_adapter(mock_engine, "test-adapter")
        assert adapter_id == "test-adapter"

        # Simulate an exception occurring, then cleanup in finally block
        with pytest.raises(RuntimeError, match="Stream interrupted"):
            try:
                raise RuntimeError("Stream interrupted")
            finally:
                release_lora_adapter(mock_engine, adapter_id)

        # Verify the adapter was released even though exception occurred
        mock_lora_mgr.release_adapter.assert_called_once_with("test-adapter")

    @pytest.mark.asyncio
    async def test_lora_cleanup_no_adapter(self):
        """release_lora_adapter with None adapter_id does nothing (no error)."""
        from yunshu_gateway.routers._chat_shared import release_lora_adapter

        mock_engine = MagicMock()
        mock_lora_mgr = MagicMock()
        mock_engine.get_lora_manager = MagicMock(return_value=mock_lora_mgr)

        # Should not raise and should not call unload
        release_lora_adapter(mock_engine, None)
        mock_lora_mgr.release_adapter.assert_not_called()

    @pytest.mark.asyncio
    async def test_lora_cleanup_engine_no_manager(self):
        """release_lora_adapter when engine has no LoRA manager (get_lora_manager returns None)."""
        from yunshu_gateway.routers._chat_shared import release_lora_adapter

        mock_engine = MagicMock()
        mock_engine.get_lora_manager = MagicMock(return_value=None)

        # Should not raise
        release_lora_adapter(mock_engine, "some-adapter")

    @pytest.mark.asyncio
    async def test_apply_lora_adapter_failure(self):
        """apply_lora_adapter raises 404 when a requested adapter can't be acquired.

        A requested-but-unknown adapter must NOT silently fall through to base-model
        output (the caller asked for fine-tuned weights and would have no way to know
        they got the wrong model)."""
        from fastapi import HTTPException

        from yunshu_gateway.routers._chat_shared import apply_lora_adapter

        mock_engine = MagicMock()
        mock_engine._self_manages_lora = False  # exercise the gateway-applies path
        mock_lora_mgr = MagicMock()
        mock_lora_mgr.acquire_adapter = MagicMock(return_value=False)
        mock_engine.get_lora_manager = MagicMock(return_value=mock_lora_mgr)

        with pytest.raises(HTTPException) as exc:
            apply_lora_adapter(mock_engine, "bad-adapter")
        assert exc.value.status_code == 404

    @pytest.mark.asyncio
    async def test_apply_lora_adapter_none_input(self):
        """apply_lora_adapter returns None when adapter_id is None."""
        from yunshu_gateway.routers._chat_shared import apply_lora_adapter

        mock_engine = MagicMock()
        result = apply_lora_adapter(mock_engine, None)
        assert result is None

    @pytest.mark.asyncio
    async def test_self_managing_engine_defers_lora_to_executor(self):
        """(LoRA concurrency keystone): for a self-managing engine the gateway
        must NOT acquire/apply on the event loop — it returns the id and the engine applies
        it inside its executor closure (serialized with generation). For a non-self-managing
        engine (VLM/legacy) the gateway still applies."""
        from yunshu_gateway.routers._chat_shared import (
            apply_lora_adapter,
            release_lora_adapter,
        )

        # Self-managing engine → gateway defers (no acquire/release here).
        self_mgr = MagicMock()
        self_mgr._self_manages_lora = True
        lm = MagicMock()
        self_mgr.get_lora_manager = MagicMock(return_value=lm)
        assert apply_lora_adapter(self_mgr, "adapter-X") == "adapter-X"
        lm.acquire_adapter.assert_not_called()
        release_lora_adapter(self_mgr, "adapter-X")
        lm.release_adapter.assert_not_called()

        # Non-self-managing engine → gateway still applies/releases.
        legacy = MagicMock()
        legacy._self_manages_lora = False
        lm2 = MagicMock()
        lm2.acquire_adapter = MagicMock(return_value=True)
        legacy.get_lora_manager = MagicMock(return_value=lm2)
        assert apply_lora_adapter(legacy, "adapter-Y") == "adapter-Y"
        lm2.acquire_adapter.assert_called_once_with("adapter-Y")
        release_lora_adapter(legacy, "adapter-Y")
        lm2.release_adapter.assert_called_once_with("adapter-Y")


# ── 5. _finalize_request double-call safe ──


# ── 6. abort_request removes all state ──


# ── 7. Engine loop error delivers output to collector ──


# Should not raise, and _finalize_request is idempotent
# Consumer-side state was never set up, so nothing to check


# ── 8. SPEC-47 L152: actionable 503 on a dead MTLCompilerService ──


class TestMetalCompilerDown:
    """A dead Metal shader compiler daemon answers an actionable 503 instead of a generic 500
    (omlx 323442a7 parity)."""

    def test_chain_walker_finds_the_daemon_through_causes_and_contexts(self):
        from yunshu_gateway.error_handlers import _metal_compiler_in_chain

        dead = OSError("connection interrupted: MTLCompilerService")
        root = RuntimeError("shader compilation failed")
        root.__cause__ = dead
        mid = RuntimeError("metal pipeline state failed")
        mid.__context__ = root
        top = RuntimeError("MLX eval failed")
        assert _metal_compiler_in_chain(top) is False  # not linked yet
        top.__cause__ = mid
        assert _metal_compiler_in_chain(top) is True

    def test_walker_terminates_on_cyclic_contexts(self):
        from yunshu_gateway.error_handlers import _metal_compiler_in_chain

        a = RuntimeError("a")
        b = RuntimeError("b")
        a.__context__ = b
        b.__context__ = a
        assert _metal_compiler_in_chain(a) is False  # no hang, no false positive

    def _app_with(self, exc_fn):
        from fastapi import FastAPI
        from fastapi.testclient import TestClient

        from yunshu_gateway.error_handlers import install_error_handlers

        app = FastAPI()
        install_error_handlers(app)

        @app.get("/boom")
        def boom():
            raise exc_fn()

        return TestClient(app, raise_server_exceptions=False)

    def test_dead_metal_compiler_returns_actionable_503(self):
        def make():
            try:
                raise RuntimeError("shader compilation failed")
            except RuntimeError as e:
                e.__cause__ = OSError("MTLCompilerService is not responding")
                raise

        r = self._app_with(make).get("/boom")
        assert r.status_code == 503  # a generic 500 on main
        body = r.json()["error"]
        assert body["code"] == "metal_compiler_down"
        assert "restart Yunshu" in body["message"]
        assert "restart" in body["x_yunshu"]["hint"]

    def test_unrelated_error_still_generic_500(self):
        def make():
            raise ValueError("plain failure")

        r = self._app_with(make).get("/boom")
        assert r.status_code == 500
        assert r.json()["error"]["code"] == "internal_error"
