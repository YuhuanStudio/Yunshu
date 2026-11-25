"""Responses previous_response_id chaining replays a client-supplied tool loop intact.

Request 1 carries user -> function_call -> function_call_output in its `input`. A later request that chains
off it must see the assistant tool_call turn next to its tool result: a bare tool message (the call dropped by
the stored snapshot) cannot be rendered by a chat template. Driven through the real route and store with a
stub engine that records the messages it is given.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine, result
from tests.support.gateway_registry import set_engine
from yunshu_gateway.main import create_app


@pytest.fixture
def served(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("m")
    seen: list[list[dict]] = []

    async def generate(prompt=None, **kw):
        seen.append(prompt)
        return result("ok", prompt_tokens=3, completion_tokens=1)

    monkeypatch.setattr(engine, "generate", generate)
    set_engine(engine)
    with TestClient(create_app()) as client:
        yield client, seen
    set_engine(None)


def test_chained_request_replays_the_assistant_tool_call_before_its_result(served):
    client, seen = served
    first = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "store": True,
            "instructions": "be terse",
            "input": [
                {"role": "user", "content": "weather in SF?"},
                {
                    "type": "function_call",
                    "call_id": "c1",
                    "name": "get_weather",
                    "arguments": "{}",
                },
                {"type": "function_call_output", "call_id": "c1", "output": "sunny"},
            ],
        },
    )
    assert first.status_code == 200, first.text
    second = client.post(
        "/v1/responses",
        json={
            "model": "m",
            "previous_response_id": first.json()["id"],
            "input": "and tomorrow?",
        },
    )
    assert second.status_code == 200, second.text
    msgs = seen[-1]
    roles = [m["role"] for m in msgs]
    tool_at = roles.index("tool")
    assert msgs[tool_at - 1]["role"] == "assistant"
    calls = msgs[tool_at - 1]["tool_calls"]
    assert calls[0]["function"]["name"] == "get_weather"
    assert calls[0]["id"] == msgs[tool_at]["tool_call_id"] == "c1"
    assert msgs[-1]["role"] == "user" and "tomorrow" in str(msgs[-1]["content"])
