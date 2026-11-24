"""Responses API behaviour that used to be pinned by grepping routers/responses.py source.

Replaces: test_responses_fc_status (function_call items carry a status in both shapes) and
test_responses_nonstream_cancel_status (a cancelled background response is stored as cancelled, never completed).
"""

from __future__ import annotations

import asyncio
import time

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def served(monkeypatch):
    monkeypatch.delenv("YUNSHU_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("YUNSHU_AUTH_DISABLED", raising=False)
    from tests.support.gateway_registry import set_engine
    from yunshu_engine.engine import Engine

    engine = Engine("/models/Qwen3.8-27B")
    engine._model = object()
    engine._running = True

    class _Tok:
        chat_template = "x"

    engine._tokenizer = _Tok()
    from yunshu_engine.tool_format import INJECTED_JSON, JSON_MESSAGE

    engine._yunshu_tool_formats = (INJECTED_JSON, JSON_MESSAGE)
    state = {"text": "hello", "gate": None, "seen_cancel": None}

    async def _generate_stream(messages=None, prompt=None, **kw):
        # the non-stream body is the fold of this stream
        from tests.support.engine_stub import chunk

        if state["gate"] is not None:
            while not state["gate"]["open"]:
                await asyncio.sleep(0.01)
        t = state["text"]
        yield chunk(
            text=t,
            new_text=t,
            prompt_tokens=3,
            completion_tokens=4,
            finished=True,
            finish_reason="stop",
        )

    monkeypatch.setattr(engine, "generate_stream", _generate_stream)
    set_engine(engine)
    yield state
    set_engine(None)


TOOL = {"type": "function", "name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}  # fmt: skip
CALL = (
    '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>'
)


def _function_calls(output):
    return [o for o in output if o["type"] == "function_call"]


def test_nonstream_function_call_item_carries_status(served):
    from yunshu_gateway.main import create_app

    served["text"] = CALL
    with TestClient(create_app()) as c:
        r = c.post(
            "/v1/responses", json={"model": "any", "input": "weather?", "tools": [TOOL]}
        )
    assert r.status_code == 200, r.text
    (call,) = _function_calls(r.json()["output"])
    assert call["name"] == "get_weather" and call["status"] == "completed"


def test_stream_function_call_item_carries_status(served, monkeypatch):
    """The streamed item and the final response agree with the non-stream shape (a status on every call item)."""
    import json

    from tests.support.engine_stub import chunk
    from tests.support.gateway_registry import registry
    from yunshu_gateway.main import create_app

    engine = registry().get_engine()

    async def generate_stream(messages=None, prompt=None, **kw):
        yield chunk(
            text=CALL,
            new_text=CALL,
            prompt_tokens=3,
            completion_tokens=4,
            finished=True,
            finish_reason="stop",
        )

    monkeypatch.setattr(engine, "generate_stream", generate_stream)
    with TestClient(create_app()) as c:
        r = c.post(
            "/v1/responses",
            json={"model": "any", "input": "weather?", "tools": [TOOL], "stream": True},
        )
    events = [
        json.loads(b.split("data: ", 1)[1])
        for b in r.text.split("\n\n")
        if "event: response.output_item.done\n" in b
    ]
    calls = [e["item"] for e in events if e["item"]["type"] == "function_call"]
    assert calls and all(c["status"] == "completed" for c in calls), r.text[-600:]


def _wait_status(c, rid, want, tries=200):
    for _ in range(tries):
        st = c.get(f"/v1/responses/{rid}").json().get("status")
        if st == want:
            return st
        time.sleep(0.02)
    return st


def test_cancelled_background_response_is_never_stored_as_completed(served):
    from yunshu_gateway.main import create_app

    served["gate"] = {"open": False}
    with TestClient(create_app()) as c:
        r = c.post(
            "/v1/responses", json={"model": "any", "input": "hi", "background": True}
        )
        assert r.status_code == 200, r.text
        rid = r.json()["id"]
        assert c.post(f"/v1/responses/{rid}/cancel").status_code == 200
        assert _wait_status(c, rid, "cancelled") == "cancelled"
        served["gate"]["open"] = (
            True  # generation finishes after the cancel: the terminal state must not flip
        )
        time.sleep(0.3)
        assert c.get(f"/v1/responses/{rid}").json()["status"] == "cancelled"


def _flaky_generate(monkeypatch, fail_on):
    """Replace the served engine's stream: call numbers in ``fail_on`` raise, the rest answer 'ok N'."""
    from tests.support.engine_stub import chunk
    from tests.support.gateway_registry import registry

    engine, calls = registry().get_engine(), []

    async def generate(messages=None, prompt=None, **kw):
        calls.append(1)
        if len(calls) in fail_on:
            raise RuntimeError("transient mid-generation failure")
        t = f"ok {len(calls)}"
        yield chunk(
            text=t,
            new_text=t,
            prompt_tokens=3,
            completion_tokens=2,
            finished=True,
            finish_reason="stop",
        )

    monkeypatch.setattr(engine, "generate_stream", generate)
    return calls


def test_n_choices_one_failing_choice_keeps_the_others(served, monkeypatch):
    """A transient failure on one of n choices returns the already generated ones, not a 5xx for the request."""
    from yunshu_gateway.main import create_app

    calls = _flaky_generate(monkeypatch, fail_on={2})
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        r = c.post("/v1/responses", json={"model": "any", "input": "hi", "n": 3})
    assert r.status_code == 200, r.text
    texts = [
        p["text"]
        for o in r.json()["output"]
        for p in o.get("content", [])
        if p.get("type") == "output_text"
    ]
    assert len(calls) == 3 and sorted(texts) == ["ok 1", "ok 3"]


def test_n_choices_all_failing_is_an_error_not_an_empty_200(served, monkeypatch):
    from yunshu_gateway.main import create_app

    _flaky_generate(monkeypatch, fail_on={1, 2})
    with TestClient(create_app(), raise_server_exceptions=False) as c:
        r = c.post("/v1/responses", json={"model": "any", "input": "hi", "n": 2})
    assert r.status_code >= 500, r.text


META = {"ticket": "T-42", "trace": "abc"}


def test_nonstream_response_echoes_client_metadata(served):
    from yunshu_gateway.main import create_app

    with TestClient(create_app()) as c:
        r = c.post(
            "/v1/responses", json={"model": "any", "input": "hi", "metadata": META}
        )
        assert r.status_code == 200, r.text
        assert r.json()["metadata"] == META
        assert c.get(f"/v1/responses/{r.json()['id']}").json()["metadata"] == META
        assert c.post("/v1/responses", json={"model": "any", "input": "hi"}).json()[
            "metadata"
        ] in (None, {})


def test_streamed_response_echoes_client_metadata(served, monkeypatch):
    import json

    from tests.support.engine_stub import chunk
    from tests.support.gateway_registry import registry
    from yunshu_gateway.main import create_app

    async def generate_stream(messages=None, prompt=None, **kw):
        yield chunk(
            text="hi",
            new_text="hi",
            prompt_tokens=3,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    monkeypatch.setattr(registry().get_engine(), "generate_stream", generate_stream)
    with TestClient(create_app()) as c:
        r = c.post(
            "/v1/responses",
            json={"model": "any", "input": "hi", "stream": True, "metadata": META},
        )
    done = [
        json.loads(b.split("data: ", 1)[1])
        for b in r.text.split("\n\n")
        if "event: response.completed\n" in b
    ]
    assert done and done[-1]["response"]["metadata"] == META, r.text[-400:]


def test_background_response_keeps_client_metadata(served):
    from yunshu_gateway.main import create_app

    with TestClient(create_app()) as c:
        r = c.post(
            "/v1/responses",
            json={"model": "any", "input": "hi", "background": True, "metadata": META},
        )
        assert r.status_code == 200, r.text
        assert r.json()["metadata"] == META
        assert _wait_status(c, r.json()["id"], "completed") == "completed"
        assert c.get(f"/v1/responses/{r.json()['id']}").json()["metadata"] == META


def test_more_than_16_metadata_pairs_is_rejected(served):
    from yunshu_gateway.main import create_app

    with TestClient(create_app()) as c:
        too_many = {str(i): "x" for i in range(17)}
        r = c.post(
            "/v1/responses", json={"model": "any", "input": "hi", "metadata": too_many}
        )
    assert r.status_code in (400, 422), r.text


def test_image_request_and_stored_stream_keep_client_metadata(served, monkeypatch):
    """The multimodal (VLM) payload and a streamed response read back with GET carry the metadata too."""
    from tests.support.engine_stub import chunk
    from tests.support.gateway_registry import registry
    from yunshu_gateway.main import create_app

    png = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
    image_input = [
        {
            "role": "user",
            "content": [
                {"type": "input_text", "text": "what?"},
                {"type": "input_image", "image_url": png},
            ],
        }
    ]

    async def generate_stream(messages=None, prompt=None, **kw):
        yield chunk(
            text="hi",
            new_text="hi",
            prompt_tokens=3,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    monkeypatch.setattr(registry().get_engine(), "generate_stream", generate_stream)
    with TestClient(create_app()) as c:
        r = c.post(
            "/v1/responses",
            json={"model": "any", "input": image_input, "metadata": META},
        )
        assert r.status_code == 200, r.text
        assert r.json()["metadata"] == META
        s = c.post(
            "/v1/responses",
            json={"model": "any", "input": "hi", "stream": True, "metadata": META},
        )
        import json

        rid = next(
            json.loads(b.split("data: ", 1)[1])["response"]["id"]
            for b in s.text.split("\n\n")
            if "event: response.created\n" in b
        )
        assert c.get(f"/v1/responses/{rid}").json()["metadata"] == META


def test_cancel_during_model_load_is_not_clobbered_by_the_completion(
    served, monkeypatch
):
    """A cancel that lands while the request awaits its model load (not yet registered with the request tracker)
    leaves 'cancelled' in the store; the generation that then runs to the end must not overwrite it."""
    import asyncio

    from tests.support.gateway_registry import registry, set_engine
    from yunshu_gateway.main import create_app

    engine = registry().get_engine()
    set_engine(None)  # multi-model mode: the engine is resolved (loaded) per request
    gate = {"open": False}

    async def get_engine_for_model(model_id):
        while not gate["open"]:
            await asyncio.sleep(0.01)
        return engine

    monkeypatch.setattr(registry(), "get_engine_for_model", get_engine_for_model)
    with TestClient(create_app()) as c:
        r = c.post(
            "/v1/responses", json={"model": "any", "input": "hi", "background": True}
        )
        assert r.status_code == 200, r.text
        rid = r.json()["id"]
        assert c.post(f"/v1/responses/{rid}/cancel").status_code == 200
        assert _wait_status(c, rid, "cancelled") == "cancelled"
        gate["open"] = True  # the load finishes, generation runs to completion
        time.sleep(0.5)
        assert c.get(f"/v1/responses/{rid}").json()["status"] == "cancelled"
