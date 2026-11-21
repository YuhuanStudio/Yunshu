"""A Responses reply that is only a function call carries no empty message item before it."""

import json

import pytest
from fastapi.testclient import TestClient

from tests.unit.engine_stub import chunk, loaded_engine, result
from yunshu_engine.tool_format import INJECTED_JSON, JSON_MESSAGE
from yunshu_gateway.engine import set_engine

TEXT = (
    "<tool_call>\n"
    + json.dumps({"name": "shell", "arguments": {"command": "pwd"}})
    + "\n</tool_call>"
)
TOOLS = [
    {
        "type": "function",
        "name": "shell",
        "description": "Run a command",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    }
]


def _post(monkeypatch, stream, lead=""):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("call-only-test")
    monkeypatch.setattr(engine, "validate_forced_tools", lambda *a: None)
    engine._yunshu_tool_formats = (INJECTED_JSON, JSON_MESSAGE)

    async def generate(messages=None, prompt=None, **kwargs):
        return result(text=lead + TEXT, prompt_tokens=20, completion_tokens=30)

    async def generate_stream(messages=None, prompt=None, **kwargs):
        out = chunk(
            text=lead + TEXT,
            new_text=lead + TEXT,
            prompt_tokens=20,
            completion_tokens=30,
            finished=True,
            finish_reason="stop",
        )
        yield out

    monkeypatch.setattr(engine, "generate", generate)
    monkeypatch.setattr(engine, "generate_stream", generate_stream)
    from yunshu_gateway.main import create_app

    set_engine(engine)
    try:
        with TestClient(create_app(), raise_server_exceptions=False) as client:
            return client.post(
                "/v1/responses",
                json={
                    "model": engine.model_name,
                    "input": "Run pwd.",
                    "stream": stream,
                    "tool_choice": {"type": "function", "name": "shell"},
                    "tools": TOOLS,
                },
            )
    finally:
        set_engine(None)


def _events(text, kind):
    return [
        json.loads(b.split("data: ", 1)[1])
        for b in text.split("\n\n")
        if f"event: {kind}\n" in b
    ]


def test_nonstream_call_is_first_output_item(monkeypatch):
    response = _post(monkeypatch, False)
    assert response.status_code == 200, response.text
    assert [i["type"] for i in response.json()["output"]] == ["function_call"]


@pytest.mark.parametrize("lead", ["", "\n\n"])
def test_stream_call_is_first_output_item(monkeypatch, lead):
    response = _post(monkeypatch, True, lead)
    assert response.status_code == 200, response.text
    done = _events(response.text, "response.completed")
    assert done, response.text[-500:]
    assert [i["type"] for i in done[-1]["response"]["output"]] == ["function_call"]
    added = _events(response.text, "response.output_item.added")
    assert [(a["output_index"], a["item"]["type"]) for a in added] == [
        (0, "function_call")
    ]
