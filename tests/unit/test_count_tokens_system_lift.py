"""(MED): /v1/messages/count_tokens double-counted lifted role="system" messages.

Generation (create_message) LIFTS any role="system" entries out of messages[] and MERGES
them with the top-level `system` into ONE canonical system block. count_tokens counted only
the top-level system and left the in-message system entries in the converted list, rendering
a SECOND <|system|> wrapper per lifted message → an overcount vs the real prompt (proven ~+5
tokens per extra system message on the real Qwen tokenizer). count_tokens now mirrors the
lift so its estimate matches what generation actually prompts.
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine
from tests.support.gateway_registry import set_engine
from yunshu_gateway.main import create_app


def _merge_system_like_w1033(top_system, msgs):
    """Faithful replica of the lift: collect top-level + in-message system parts into
    ONE block, and the surviving non-system messages separately (mirrors generation)."""
    parts = []
    if top_system:
        parts.append(top_system)
    parts.extend(c for r, c in msgs if r == "system")
    parts = [p for p in parts if p]
    survivors = [(r, c) for r, c in msgs if r != "system"]
    return parts, survivors


def test_lifted_system_messages_merge_into_one_block():
    parts, survivors = _merge_system_like_w1033(
        "S0", [("system", "S1"), ("user", "hi"), ("system", "S2")]
    )
    # all three system texts in ONE block, top-level first then in-message order
    assert parts == ["S0", "S1", "S2"]
    # the system messages are removed from the conversational turns (no double-count)
    assert survivors == [("user", "hi")]


def test_no_system_messages_unchanged():
    parts, survivors = _merge_system_like_w1033(
        None, [("user", "a"), ("assistant", "b")]
    )
    assert parts == []
    assert survivors == [("user", "a"), ("assistant", "b")]


class _Tok:
    """Every system turn the template renders costs a 4-token wrapper, so an unlifted system message counts more."""

    chat_template = "x"
    bos_token = None

    def apply_chat_template(self, messages, tokenize=False, **kw):
        return " ".join(
            ("<s> " * 4 if m["role"] == "system" else "") + str(m["content"])
            for m in messages
        )

    def encode(self, text, add_special_tokens=True):
        return text.split()


def _count(monkeypatch, **body):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("claude-3")
    engine._tokenizer = _Tok()
    monkeypatch.setattr(engine, "_default_enable_thinking", lambda *a, **k: False)
    set_engine(engine)
    try:
        r = TestClient(create_app(), raise_server_exceptions=False).post(
            "/v1/messages/count_tokens", json={"model": "claude-3", **body}
        )
        assert r.status_code == 200, r.text
        return r.json()["input_tokens"]
    finally:
        set_engine(None)


def test_count_tokens_lifts_system_messages_like_generation(monkeypatch):
    user = {"role": "user", "content": "hi"}
    top = _count(monkeypatch, system="S0 S1", messages=[user])
    lifted = _count(
        monkeypatch, system="S0", messages=[{"role": "system", "content": "S1"}, user]
    )
    assert (
        lifted == top
    )  # one merged system block, not a second wrapper for the in-message one
