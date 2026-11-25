"""Single-model mode serves the loaded model under ANY requested name.

The quickstart (and most local-server clients) send model="local". In
single-model mode (YUNSHU_MODEL set, no model manager) the global engine is the
only model, so the chat endpoint must serve it regardless of the requested name
— matching Ollama / LM Studio / llama.cpp. Previously a name that didn't echo
the on-disk model id 404'd, breaking every copy-pasted quickstart request.
"""

import asyncio
import json
from unittest.mock import patch

from tests.support.engine_stub import result, stream_of_generate
from tests.support.gateway_registry import registry
from yunshu_engine.engine import Engine
from yunshu_gateway.routers.chat import create_chat_completion
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
from yunshu_gateway.wire.parsers.openai_messages import ChatMessage


class _FakeTokenizer:
    def encode(self, text, *a, **k):
        return text.split()

    def apply_chat_template(self, *a, **k):
        raise RuntimeError("no template in test")


class _NameMismatchEngine(Engine):
    """Loaded single-model engine whose id does NOT match the requested name
    (resolve_model_id -> False), e.g. the on-disk path vs. model='local'."""

    def __init__(self):
        super().__init__("on-disk-id")
        self._model = object()
        self._running = True
        self._tokenizer = _FakeTokenizer()

    def resolve_model_id(self, model):
        return False  # the requested name never matches the on-disk id

    async def generate(self, *a, **k):
        return result("Hello!", prompt_tokens=3, completion_tokens=1)


def _mock_request():
    r = type("R", (), {})()
    r.state = type("S", (), {})()
    r.state.rbac_key = None
    r.state.request_id = "test"
    r.app = type("A", (), {})()
    r.app.state = type("AS", (), {})()
    r.app.state.registry = registry()
    return r


def _engine():
    eng = _NameMismatchEngine()
    eng.generate_stream = stream_of_generate(eng)
    return eng


def _run(model_name):
    req = ChatCompletionRequest(
        model=model_name, messages=[ChatMessage(role="user", content="hi")]
    )
    with (
        patch.object(registry(), "engine", _engine()),
        patch.object(registry(), "model_manager", None),
        patch("yunshu_gateway.routers.chat.validate_context_window", return_value=None),
    ):
        result = asyncio.new_event_loop().run_until_complete(
            create_chat_completion(req, _mock_request())
        )
    return json.loads(result.body)


def test_single_model_serves_model_local():
    body = _run("local")  # the quickstart's name — must NOT 404
    assert body["choices"][0]["message"]["content"] == "Hello!"


def test_single_model_serves_arbitrary_name():
    body = _run("gpt-4o")  # any name resolves to the one loaded model
    assert body["choices"][0]["message"]["content"] == "Hello!"
