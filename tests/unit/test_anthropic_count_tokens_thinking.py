"""count_tokens counts the thinking instruction only for a model that is sent it.

A model whose template reasons natively (card: reasoning.supported) gets no <think> instruction on
/v1/messages, so count_tokens must not add its words either (it over-counted before).
"""

from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine
from tests.support.gateway_registry import set_engine


class _Tok:
    chat_template = "x"
    bos_token = None

    def apply_chat_template(self, messages, tokenize=False, **kw):
        return " ".join(str(m["content"]) for m in messages)

    def encode(self, text, add_special_tokens=True):
        return text.split()


def _count(monkeypatch, native: bool, thinking: dict | None) -> int:
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    from yunshu_gateway.wire import anthropic_dialect

    monkeypatch.setattr(
        anthropic_dialect, "model_reasons_natively", lambda _r, m: native
    )
    engine = loaded_engine("claude-3")
    engine._tokenizer = _Tok()
    set_engine(engine)
    try:
        from yunshu_gateway.main import create_app

        body = {
            "model": "claude-3",
            "messages": [{"role": "user", "content": "Say hi."}],
        }
        if thinking:
            body["thinking"] = thinking
        r = TestClient(create_app(), raise_server_exceptions=False).post(
            "/v1/messages/count_tokens", json=body
        )
        assert r.status_code == 200, r.text
        return r.json()["input_tokens"]
    finally:
        set_engine(None)
        os.environ.pop("YUNSHU_AUTH_DISABLED", None)


@pytest.mark.parametrize("native", [True, False])
def test_count_tokens_instruction_only_for_non_native_models(monkeypatch, native):
    plain = _count(monkeypatch, native, None)
    thinking = _count(monkeypatch, native, {"type": "enabled", "budget_tokens": 2048})
    if native:
        assert thinking == plain
    else:
        assert thinking > plain
