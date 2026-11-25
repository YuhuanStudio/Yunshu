"""/v1/messages through the real route with a stub engine (CPU only).

- Native-thinking models emit <think> CoT whatever the request's thinking config says: both the non-stream
  and the stream path must split it into a thinking block instead of leaking it into the visible text
  (or dropping it).
- A cache_control breakpoint on a system block is billed as cache_creation_input_tokens on both paths:
  the count is what the engine's prefix cache wrote on the request's plan (not 0, not capped at 1).
"""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from tests.support.engine_stub import chunk, loaded_engine, result
from tests.support.gateway_registry import set_engine
from yunshu_gateway.main import create_app

THINK_TEXT = "<think>weigh it up</think>the answer"
SYSTEM = [
    {
        "type": "text",
        "text": "alpha beta gamma",
        "cache_control": {"type": "ephemeral"},
    },
    {"type": "text", "text": "delta epsilon"},
]


class _Tok:
    def encode(self, text, add_special_tokens=False):
        return text.split()  # one token per whitespace-word


def _bill_cache_write(kwargs) -> None:
    """What the engine's prefix cache does: record the tokens it wrote on the request's plan."""
    plan = kwargs.get("prompt_cache_plan")
    if plan is not None:
        plan["written"] = 7


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    eng = loaded_engine("claude-3", tokenizer=_Tok())
    monkeypatch.setattr(eng, "validate_forced_tools", lambda *a: None)

    async def generate(*a, **k):
        _bill_cache_write(k)
        return result(
            text=THINK_TEXT, prompt_tokens=10, completion_tokens=5, finish_reason="stop"
        )

    async def generate_stream(*a, **k):
        _bill_cache_write(k)
        acc = ""
        # the engine splits reasoning itself and tags those tokens current_state="reasoning"
        pieces = [("weigh ", True), ("it up", True), ("the ", False), ("answer", False)]
        for i, (piece, reasoning) in enumerate(pieces):
            acc += piece
            last = i == len(pieces) - 1
            yield chunk(
                text=acc,
                new_text=piece,
                current_state="reasoning" if reasoning else "normal",
                prompt_tokens=10,
                completion_tokens=i + 1,
                finished=last,
                finish_reason="stop" if last else None,
            )

    monkeypatch.setattr(eng, "generate", generate)
    monkeypatch.setattr(eng, "generate_stream", generate_stream)
    set_engine(eng)
    yield eng
    set_engine(None)


def _body(stream: bool, **extra) -> dict:
    return {
        "model": "claude-3",
        "max_tokens": 64,
        "stream": stream,
        "messages": [{"role": "user", "content": "Hi"}],
        **extra,
    }


def _sse(resp) -> list[tuple[str, dict]]:
    out, ev = [], ""
    for line in resp.text.splitlines():
        if line.startswith("event: "):
            ev = line[7:]
        elif line.startswith("data: "):
            out.append((ev, json.loads(line[6:])))
    return out


def _post(body):
    with TestClient(create_app(), raise_server_exceptions=False) as client:
        return client.post("/v1/messages", json=body)


def test_nonstream_cot_is_split_without_any_thinking_config(engine):
    r = _post(_body(False))
    assert r.status_code == 200, r.text
    blocks = {b["type"]: b for b in r.json()["content"]}
    assert "weigh it up" in blocks["thinking"]["thinking"]
    assert blocks["text"]["text"].strip() == "the answer"
    assert "<think>" not in r.text and "</think>" not in r.text


def test_stream_cot_is_routed_to_thinking_deltas_without_any_thinking_config(engine):
    r = _post(_body(True))
    assert r.status_code == 200, r.text
    deltas = [d["delta"] for ev, d in _sse(r) if ev == "content_block_delta"]
    thinking = "".join(
        d.get("thinking", "") for d in deltas if d["type"] == "thinking_delta"
    )
    text = "".join(d.get("text", "") for d in deltas if d["type"] == "text_delta")
    assert "weigh it up" in thinking
    assert text.strip() == "the answer"
    assert "<think>" not in text and "</think>" not in text


def test_nonstream_system_breakpoint_is_billed_as_the_engine_written_count(engine):
    r = _post(_body(False, system=SYSTEM))
    assert r.status_code == 200, r.text
    assert r.json()["usage"]["cache_creation_input_tokens"] == 7


def test_stream_system_breakpoint_is_billed_as_the_engine_written_count(engine):
    r = _post(_body(True, system=SYSTEM))
    assert r.status_code == 200, r.text
    usage = {}
    for ev, d in _sse(r):
        if ev in ("message_start", "message_delta"):
            usage.update(d.get("usage") or d.get("message", {}).get("usage") or {})
    assert usage["cache_creation_input_tokens"] == 7
