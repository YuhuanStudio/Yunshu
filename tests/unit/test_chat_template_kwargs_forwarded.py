"""chat_template_kwargs reach the engine: the compaction summary request's yunshu_answer_now rides in them."""

import os

import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def _engine():
    os.environ["YUNSHU_AUTH_DISABLED"] = "true"
    from tests.support.engine_stub import loaded_engine
    from tests.support.gateway_registry import set_engine

    engine = loaded_engine("test-model")
    yield engine, set_engine
    set_engine(None)
    os.environ.pop("YUNSHU_AUTH_DISABLED", None)


def test_chat_forwards_chat_template_kwargs(_engine, monkeypatch):
    from tests.support.engine_stub import result
    from yunshu_gateway.main import create_app

    engine, set_engine = _engine
    set_engine(engine)
    captured = {}

    async def _fake(*args, **kwargs):
        captured.update(kwargs)
        return result(
            text="ok",
            new_text="ok",
            prompt_tokens=1,
            completion_tokens=1,
            finished=True,
            finish_reason="stop",
        )

    monkeypatch.setattr(engine, "generate", _fake)
    client = TestClient(create_app(), raise_server_exceptions=False)
    r = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"yunshu_answer_now": {"prefill": "S"}},
        },
    )
    assert r.status_code == 200, r.text
    assert captured["chat_template_kwargs"] == {"yunshu_answer_now": {"prefill": "S"}}
