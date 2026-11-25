"""the vLLM/SGLang-parity sampling controls (min_tokens / ignore_eos /
suppress_tokens) were honored on /v1/chat/completions + /v1/completions but were never
declared or plumbed on /v1/responses or /v1/messages (Anthropic) — so a request setting
them got them SILENTLY ignored. They must now be accepted and forwarded."""

from __future__ import annotations

import pytest


def test_responses_request_accepts_w735_fields():
    from yunshu_gateway.wire.parsers.responses import ResponsesRequest

    req = ResponsesRequest(
        model="m",
        input="hi",
        min_tokens=8,
        ignore_eos=True,
        suppress_tokens=[1, 2, 3],
    )
    assert req.min_tokens == 8
    assert req.ignore_eos is True
    assert req.suppress_tokens == [1, 2, 3]
    # defaults keep old behavior
    d = ResponsesRequest(model="m", input="hi")
    assert d.min_tokens == 0 and d.ignore_eos is False and d.suppress_tokens is None


def test_messages_request_accepts_w735_fields():
    from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest

    req = AnthropicMessagesRequest(
        model="m",
        max_tokens=16,
        messages=[{"role": "user", "content": "hi"}],
        min_tokens=4,
        ignore_eos=True,
        suppress_tokens=[9],
    )
    assert req.min_tokens == 4 and req.ignore_eos is True and req.suppress_tokens == [9]


def test_min_tokens_negative_rejected():
    from pydantic import ValidationError

    from yunshu_gateway.wire.parsers.responses import ResponsesRequest

    with pytest.raises(ValidationError):
        ResponsesRequest(model="m", input="hi", min_tokens=-1)


def test_responses_forwards_w735_at_every_engine_site(monkeypatch):
    """min_tokens / ignore_eos / suppress_tokens reach the engine from Responses and Messages,
    stream and non-stream (an n=2 non-stream Responses runs the engine once per choice)."""
    from tests.support.wire_harness import Script, install

    client, eng = install(monkeypatch, Script())
    extra = {"min_tokens": 2, "ignore_eos": True, "suppress_tokens": [7]}
    cells = []
    for stream in (False, True):
        cells.append(
            client.post(
                "/v1/responses",
                json={"model": "m", "input": "hi", "stream": stream, **extra},
            )
        )
        cells.append(
            client.post(
                "/v1/messages",
                json={
                    "model": "m",
                    "max_tokens": 16,
                    "messages": [{"role": "user", "content": "hi"}],
                    "stream": stream,
                    **extra,
                },
            )
        )
    cells.append(
        client.post(
            "/v1/responses", json={"model": "m", "input": "hi", "n": 2, **extra}
        )
    )
    assert all(r.status_code == 200 for r in cells)
    assert len(eng.calls) == 6
    for call in eng.calls:
        assert call["min_tokens"] == 2 and call["ignore_eos"] is True
        assert call["suppress_tokens"] == [7]
