"""Byte-level golden of the three streaming converters (chat, responses, anthropic).

A scripted engine feeds fixed RequestOutput sequences through each router's stream function;
the emitted SSE bytes (ids and timestamps normalised) must equal the recorded golden. The
goldens were recorded before the shared OutputEvents layer replaced the three hand-written
state machines, so they pin that the move changed no byte. Regenerate only on an intended
wire change: YUNSHU_REGEN_STREAM_GOLDEN=1 (the settings registry has no such flag; it is a
test-only switch read from the environment on purpose).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path

import pytest

from tests.support.stream_scenarios import (
    _TOOLS_ANTH,
    _TOOLS_CHAT,
    _TOOLS_RESP,
    SCENARIOS,
    _Engine,
)
from yunshu_gateway.wire.parsers.anthropic import AnthropicMessagesRequest
from yunshu_gateway.wire.parsers.completions import CompletionRequest
from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest
from yunshu_gateway.wire.parsers.responses import ResponsesRequest

GOLDEN = Path(__file__).parent.parent / "fixtures" / "stream_golden.json"

_NORM = [
    (
        re.compile(r"(chatcmpl|cmpl|resp|msg|rs|fc|call|toolu)[-_][0-9a-f]{8,}"),
        r"\1-ID",
    ),
    (
        re.compile(r'"(created|failed|completed|incomplete)(_at)?": ?\d+(\.\d+)?'),
        r'"\1": 0',
    ),
    (re.compile(r'"(id|call_id)": ?"[A-Za-z0-9_-]{20,}"'), r'"\1": "ID"'),
]


def _norm(blob: str) -> str:
    for rx, rep in _NORM:
        blob = rx.sub(rep, blob)
    return blob


@pytest.fixture(autouse=True)
def _no_metrics(monkeypatch):
    """The goldens do not record tokens. A bare ``router._record_metrics = ...`` assignment leaked past the test and silenced the recorder for
    every later test on the xdist worker (test_single_metrics_store saw counters that never moved, 11-24)."""
    from yunshu_gateway.routers import anthropic, chat, completions, responses

    for mod in (chat, anthropic, responses, completions):
        monkeypatch.setattr(mod, "_record_metrics", lambda *a, **k: None)


def _run(coro_gen) -> list[str]:
    async def collect():
        return [
            _norm(c.decode() if isinstance(c, bytes) else c) async for c in coro_gen()
        ]

    return asyncio.run(collect())


def _chat(engine, opts):
    from yunshu_gateway.routers import chat

    req = ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": "q"}],
        stream=True,
        tools=_TOOLS_CHAT if opts.get("tools") else None,
        stop=opts.get("stop"),
        logprobs=opts.get("logprobs") or None,
        top_logprobs=1 if opts.get("logprobs") else None,
        stream_options={"include_usage": True},
    )
    return _run(
        lambda: chat._stream_vlm_response(
            engine,
            [],
            req,
            "chatcmpl-0123456789abcdef",
            None,
            json_schema=opts.get("json_schema"),
        )
    )


def _anth(engine, opts):
    from yunshu_gateway.routers import anthropic

    req = AnthropicMessagesRequest(
        model="m",
        max_tokens=64,
        messages=[{"role": "user", "content": "q"}],
        stream=True,
        tools=_TOOLS_ANTH if opts.get("tools") else None,
        stop_sequences=opts.get("stop"),
    )
    return _run(
        lambda: anthropic._stream_anthropic(engine, [], req, opts.get("stop"), None)
    )


def _resp(engine, opts):
    from yunshu_gateway.routers import responses

    req = ResponsesRequest(
        model="m",
        input="q",
        stream=True,
        tools=_TOOLS_RESP if opts.get("tools") else None,
        stop=opts.get("stop"),
        logprobs=opts.get("logprobs") or None,
        top_logprobs=1 if opts.get("logprobs") else None,
    )
    return _run(
        lambda: responses._stream_response(
            engine, req, [], "resp-0123456789abcdef", opts.get("json_schema")
        )
    )


def _comp(engine, opts):
    from yunshu_gateway.routers import completions

    req = CompletionRequest(
        model="m",
        prompt="q",
        stream=True,
        n=opts.get("n", 1),
        echo=opts.get("echo", False),
        stop=opts.get("stop"),
        logprobs=1 if opts.get("logprobs") else None,
        stream_options={"include_usage": True},
    )
    return _run(
        lambda: completions._stream_completion(
            engine,
            "q",
            req,
            "cmpl-0123456789abcdef",
            None,
            json_schema=opts.get("json_schema"),
        )
    )


_ROUTERS = {
    "chat": _chat,
    "anthropic": _anth,
    "responses": _resp,
    "completions": _comp,
}


def _record(router: str, scenario: str) -> list[str]:
    outputs, opts = SCENARIOS[scenario]
    try:
        return _ROUTERS[router](_Engine(outputs), opts)
    except Exception as exc:  # a raised error is part of the contract too
        return [f"RAISED {type(exc).__name__}: {exc}"]


def _golden() -> dict:
    return json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}


def _cells():
    for scenario in sorted(SCENARIOS):
        opts = SCENARIOS[scenario][1]
        for router in sorted(_ROUTERS):
            if opts.get("only") and router not in opts["only"]:
                continue
            if router == "completions" and opts.get("tools"):
                continue  # the legacy completions API has no tools
            yield router, scenario


@pytest.mark.parametrize(("router", "scenario"), list(_cells()))
def test_stream_bytes_equal_golden(router, scenario):
    got = _record(router, scenario)
    key = f"{router}/{scenario}"
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        data = _golden()
        data[key] = got
        GOLDEN.parent.mkdir(exist_ok=True)
        GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        print("GOLDEN-BEGIN", json.dumps({key: got}), "GOLDEN-END")
        return
    want = _golden()[key]
    assert got == want
