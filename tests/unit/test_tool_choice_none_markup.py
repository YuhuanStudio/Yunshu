"""tool_choice "none": no call is surfaced and the reply carries no call markup (chat and Responses, stream and not)."""

import json

import pytest
from fastapi.testclient import TestClient

from tests.support.engine_stub import chunk, loaded_engine, result
from tests.support.gateway_registry import set_engine
from yunshu_engine.tool_format import INJECTED_JSON, JSON_MESSAGE

CALL = '<tool_call>\n{"name": "shell", "arguments": {"command": "pwd"}}\n</tool_call>'
FN = {
    "name": "shell",
    "description": "d",
    "parameters": {"type": "object", "properties": {"command": {"type": "string"}}},
}


def _client(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("none-markup")
    monkeypatch.setattr(engine, "validate_forced_tools", lambda *a: None)
    engine._yunshu_tool_formats = (INJECTED_JSON, JSON_MESSAGE)

    async def generate(messages=None, prompt=None, **kw):
        return result(text="Hello " + CALL, prompt_tokens=5, completion_tokens=9)

    async def generate_stream(messages=None, prompt=None, **kw):
        yield chunk(
            text="Hello " + CALL,
            new_text="Hello " + CALL,
            prompt_tokens=5,
            completion_tokens=9,
            finished=True,
            finish_reason="stop",
        )

    monkeypatch.setattr(engine, "generate", generate)
    monkeypatch.setattr(engine, "generate_stream", generate_stream)
    from yunshu_gateway.main import create_app

    set_engine(engine)
    return engine, TestClient(create_app(), raise_server_exceptions=False)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("api", ["chat", "responses"])
def test_none_surfaces_no_call(monkeypatch, api, stream):
    engine, client = _client(monkeypatch)
    try:
        if api == "chat":
            body = {
                "model": engine.model_name,
                "messages": [{"role": "user", "content": "x"}],
                "tools": [{"type": "function", "function": FN}],
            }
            path = "/v1/chat/completions"
        else:
            body = {
                "model": engine.model_name,
                "input": "x",
                "tools": [{"type": "function", **FN}],
            }
            path = "/v1/responses"
        r = client.post(path, json={**body, "tool_choice": "none", "stream": stream})
        assert r.status_code == 200, r.text
        assert "function_call" not in r.text and '"tool_calls": [' not in r.text
        assert "<tool_call>" not in r.text
        assert '"finish_reason": "tool_calls"' not in r.text
        assert "Hello" in r.text
    finally:
        set_engine(None)
