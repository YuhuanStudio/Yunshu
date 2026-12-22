"""count_tokens' chat-template render + encode must run OFF the event loop.

A long prompt's ``apply_chat_template`` + ``encode`` is CPU-bound; left on the loop it
stalls every other stream the gateway serves — the /health gap a 400k-token
``POST /v1/messages/count_tokens`` produced (382 ms -> 27 ms once moved to a worker
thread, omlx c1aa36c1). The render is delegated through ``asyncio.to_thread``, so it
runs on a different thread than the handler's event-loop-side work.

The loop-side reference is ``convert_messages``: it runs on the event loop (before the
render) on BOTH the old inline path and the fix, so comparing the two thread idents
distinguishes them — inline render shares the loop thread (fails on main), a threaded
render does not.
"""

from __future__ import annotations

import threading

from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine
from tests.support.gateway_registry import set_engine
from yunshu_gateway.main import create_app
from yunshu_gateway.routers import anthropic as A  # noqa: N812


class _RecordingTok:
    """Minimal chat tokenizer that records the thread its render runs on."""

    bos_token = None
    chat_template = "x"

    def __init__(self) -> None:
        self.render_thread: int | None = None
        self.encode_thread: int | None = None

    def apply_chat_template(self, messages, tokenize=False, **kw):
        self.render_thread = threading.get_ident()
        return " ".join(str(m["content"]) for m in messages)

    def encode(self, text, add_special_tokens=True):
        self.encode_thread = threading.get_ident()
        return text.split()


def test_count_tokens_renders_off_the_event_loop(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("claude-3")
    tok = _RecordingTok()
    engine._tokenizer = tok
    monkeypatch.setattr(engine, "_default_enable_thinking", lambda *a, **k: False)

    # convert_messages runs on the event loop (ahead of the render) on both paths —
    # it is the loop-side reference thread.
    loop = {}
    real_convert = A.convert_messages

    def spy_convert(*a, **kw):
        loop["ident"] = threading.get_ident()
        return real_convert(*a, **kw)

    monkeypatch.setattr(A, "convert_messages", spy_convert)

    set_engine(engine)
    try:
        r = TestClient(create_app(), raise_server_exceptions=False).post(
            "/v1/messages/count_tokens",
            json={"model": "claude-3", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert r.status_code == 200, r.text
    finally:
        set_engine(None)

    assert tok.render_thread is not None, "the chat template never rendered"
    assert tok.encode_thread is not None, "the prompt never encoded"
    assert "ident" in loop, "convert_messages was not reached"
    # The render and the encode must NOT run on the event-loop thread. On the old inline
    # path they share it (this assertion fails); delegated to a worker they do not.
    assert tok.render_thread != loop["ident"], (
        "count_tokens rendered the chat template on the event loop — a long prompt's "
        "render+encode would stall every other stream the gateway serves"
    )
    assert tok.encode_thread != loop["ident"], (
        "count_tokens encoded on the event loop — a long prompt's encode would stall "
        "every other stream the gateway serves"
    )
