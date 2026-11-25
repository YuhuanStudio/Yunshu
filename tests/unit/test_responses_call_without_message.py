"""A Responses reply that is only a function call carries no empty message item before it."""

import json

import pytest
from fastapi.testclient import TestClient

from tests.support.engine_stub import chunk, loaded_engine, result
from tests.support.gateway_registry import set_engine
from yunshu_engine.tool_format import INJECTED_JSON, JSON_MESSAGE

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


def _post(monkeypatch, stream, lead="", choice=None, text=None):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("call-only-test")
    monkeypatch.setattr(engine, "validate_forced_tools", lambda *a: None)
    engine._yunshu_tool_formats = (INJECTED_JSON, JSON_MESSAGE)

    async def generate(messages=None, prompt=None, **kwargs):
        return result(
            text=lead + (TEXT if text is None else text),
            prompt_tokens=20,
            completion_tokens=30,
        )

    async def generate_stream(messages=None, prompt=None, **kwargs):
        out = chunk(
            text=lead + (TEXT if text is None else text),
            new_text=lead + (TEXT if text is None else text),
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
                    "tool_choice": choice or {"type": "function", "name": "shell"},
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


@pytest.mark.parametrize("stream", [False, True])
def test_required_tool_choice_also_leads_with_the_call(monkeypatch, stream):
    """tool_choice "required" (REL item 1): the call is output[0], no empty message item before it."""
    response = _post(monkeypatch, stream, choice="required")
    assert response.status_code == 200, response.text
    if stream:
        output = _events(response.text, "response.completed")[-1]["response"]["output"]
    else:
        output = response.json()["output"]
    assert [i["type"] for i in output] == ["function_call"]


@pytest.mark.parametrize("choice", ["required", {"type": "function", "name": "shell"}])
def test_forced_choice_without_a_call_is_an_error_not_an_empty_message(
    monkeypatch, choice
):
    """gwaudit #1: a forced call that parsed to nothing used to come back as completed + an empty
    message item; the guarantee now fails loudly and says why."""
    r = _post(monkeypatch, False, choice=choice, text="I will not call anything.")
    assert r.status_code >= 500, r.text
    assert "tool_choice requires a function call" in r.text
    s = _post(monkeypatch, True, choice=choice, text="I will not call anything.")
    failed = _events(s.text, "response.failed")
    assert failed and "tool_choice requires a function call" in json.dumps(failed[-1])
    assert not _events(s.text, "response.completed")


def test_auto_choice_without_a_call_keeps_its_text(monkeypatch):
    r = _post(monkeypatch, False, choice="auto", text="plain answer")
    assert r.status_code == 200
    assert r.json()["output"][-1]["content"][0]["text"] == "plain answer"


def test_tool_choice_is_validated_on_responses():
    """gwaudit #4: "banana" used to behave as auto; "required" with no tools is a 422 like chat."""
    from pydantic import ValidationError

    from yunshu_gateway.wire.parsers.responses import ResponsesRequest

    for bad in ({"tool_choice": "banana"}, {"tool_choice": "required"}):
        with pytest.raises(ValidationError):
            ResponsesRequest(model="m", input="hi", **bad)
    ResponsesRequest(model="m", input="hi", tool_choice="required", tools=TOOLS)
    ResponsesRequest(model="m", input="hi", tool_choice="auto")
