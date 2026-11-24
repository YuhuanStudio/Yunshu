"""count_tokens renders with the engine's thinking default, the prompt a messages request sends."""

import os

from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine
from tests.support.gateway_registry import set_engine


class _ThinkTok:
    """Renders 7 extra words when thinking is on (Gemma-4's template default)."""

    chat_template = "x"
    bos_token = None

    def apply_chat_template(self, messages, tokenize=False, **kw):
        body = " ".join(
            ("<s> " * 4 if m["role"] == "system" else "") + str(m["content"])
            for m in messages
        )
        return ("think " * 7 if kw.get("enable_thinking", True) else "") + body

    def encode(self, text, add_special_tokens=True):
        return text.split()


def test_count_uses_the_engine_thinking_default(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("claude-3")
    engine._tokenizer = _ThinkTok()
    monkeypatch.setattr(engine, "_default_enable_thinking", lambda *a, **k: False)

    def fold(messages):  # the family adapter: system text joins the first user turn
        sys_ = " ".join(m["content"] for m in messages if m["role"] == "system")
        rest = [dict(m) for m in messages if m["role"] != "system"]
        rest[0]["content"] = sys_ + " " + rest[0]["content"]
        return rest

    monkeypatch.setattr(engine, "_prepare_template_messages", fold)
    set_engine(engine)
    try:
        from yunshu_gateway.main import create_app

        r = TestClient(create_app(), raise_server_exceptions=False).post(
            "/v1/messages/count_tokens",
            json={
                "model": "claude-3",
                "system": "Be terse.",
                "messages": [{"role": "user", "content": "Say hi."}],
            },
        )
        assert r.status_code == 200, r.text
        assert (
            r.json()["input_tokens"] == 4
        )  # "Be terse. Say hi.", no system turn rendered
    finally:
        set_engine(None)
        os.environ.pop("YUNSHU_AUTH_DISABLED", None)
