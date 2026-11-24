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

from yunshu_engine.request import RequestOutput

GOLDEN = Path(__file__).parent.parent / "fixtures" / "stream_golden.json"

_TOOLS_CHAT = [
    {
        "type": "function",
        "function": {
            "name": "f",
            "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
        },
    }
]
_TOOLS_ANTH = [
    {
        "name": "f",
        "description": "d",
        "input_schema": {"type": "object", "properties": {"x": {"type": "integer"}}},
    }
]
_TOOLS_RESP = [
    {
        "type": "function",
        "name": "f",
        "parameters": {"type": "object", "properties": {"x": {"type": "integer"}}},
    }
]
_CALL = '<tool_call>{"name":"f","arguments":{"x":1}}</tool_call>'


def _lp(n):
    return {
        "token": f"t{n}",
        "logprob": -float(n),
        "top_logprobs": [{"token": f"t{n}", "logprob": -float(n)}],
    }


def _o(text="", *, state="normal", finish=None, n=0, stop_hit=False, lp=False, **kw):
    return dict(
        new_text=text,
        current_state=state,
        finish_reason=finish,
        finished=finish is not None,
        prompt_tokens=kw.pop("prompt_tokens", 5),
        completion_tokens=n,
        stopped_by_stop_sequence=stop_hit,
        logprobs=[_lp(n)] if lp else None,
        **kw,
    )


# name -> (outputs, options)
SCENARIOS: dict[str, tuple[list[dict], dict]] = {
    "text": (
        [_o("Hel", n=1), _o("lo", n=2), _o(" there", n=3), _o("", n=3, finish="stop")],
        {},
    ),
    "text_length": ([_o("abc", n=1), _o("def", n=2, finish="length")], {}),
    "reasoning_text": (
        [
            _o("think ", state="reasoning", n=1, reasoning_tokens=1),
            _o("more", state="reasoning", n=2, reasoning_tokens=2),
            _o("answer", n=3, reasoning_tokens=2),
            _o("", n=3, finish="stop", reasoning_tokens=2),
        ],
        {},
    ),
    "reasoning_only": (
        [
            _o("hmm", state="reasoning", n=1, reasoning_tokens=1),
            _o("", state="reasoning", n=1, finish="length", reasoning_tokens=1),
        ],
        {},
    ),
    "tool_call": (
        [
            _o("Sure. ", n=1),
            _o("<tool_", n=2),
            _o(_CALL[len("<tool_") :], n=3),
            _o("", n=3, finish="stop"),
        ],
        {"tools": True},
    ),
    "tool_call_only": (
        [_o(_CALL[:20], n=1), _o(_CALL[20:], n=2), _o("", n=2, finish="stop")],
        {"tools": True},
    ),
    "two_tool_calls": (
        [_o(_CALL + _CALL, n=2), _o("", n=2, finish="stop")],
        {"tools": True},
    ),
    "tool_truncated": ([_o(_CALL[:30], n=1, finish="length")], {"tools": True}),
    "stop_text_trimmed": (
        [_o("one ", n=1), _o("two", n=2), _o("", n=3, finish="stop", stop_hit=True)],
        {"stop": ["END"]},
    ),
    "stop_text_contained": (
        [_o("one ", n=1), _o("two END", n=2), _o("", n=3, finish="stop")],
        {"stop": ["END"]},
    ),
    "stop_two_seqs_trimmed": (
        [_o("a b", n=2), _o("", n=3, finish="stop", stop_hit=True)],
        {"stop": ["X", "Y"]},
    ),
    "stop_contained_multitoken": (
        [_o("abc ", n=1), _o("de", n=2), _o("f", n=3), _o("g", n=4, finish="stop")],
        {"stop": ["efg"]},
    ),
    "logprobs": (
        [_o("a", n=1, lp=True), _o("b", n=2, lp=True), _o("", n=2, finish="stop")],
        {"logprobs": True},
    ),
    "tool_logprobs": (
        [
            _o("a", n=1, lp=True),
            _o("<tool_", n=2, lp=True),
            _o(_CALL[len("<tool_") :], n=3, lp=True),
            _o("", n=3, finish="stop", lp=True),
        ],
        {"tools": True, "logprobs": True},
    ),
    "reasoning_logprobs": (
        [
            _o("hm", state="reasoning", n=1, lp=True, reasoning_tokens=1),
            _o("ok", n=2, lp=True, reasoning_tokens=1),
            _o("", n=2, finish="stop", lp=True, reasoning_tokens=1),
        ],
        {"logprobs": True},
    ),
    "reasoning_tool_logprobs": (
        [
            _o("hm", state="reasoning", n=1, lp=True, reasoning_tokens=1),
            _o("Sure. ", n=2, lp=True, reasoning_tokens=1),
            _o("<tool_", n=3, lp=True, reasoning_tokens=1),
            _o(_CALL[len("<tool_") :], n=4, lp=True, reasoning_tokens=1),
            _o("", n=4, finish="stop", lp=True, reasoning_tokens=1),
        ],
        {"tools": True, "logprobs": True},
    ),
    "text_whitespace_tool": (
        [_o("  ", n=1), _o("\n", n=2), _o(_CALL, n=3), _o("", n=3, finish="stop")],
        {"tools": True},
    ),
    "n2": (
        [_o("ab", n=1), _o("", n=1, finish="stop")],
        {"n": 2, "only": ["completions"]},
    ),
    "echo": (
        [_o("ab", n=1), _o("", n=1, finish="stop")],
        {"echo": True, "only": ["completions"]},
    ),
    "completion_logprobs": (
        [_o("a", n=1, lp=True), _o("b", n=2, lp=True), _o("", n=2, finish="stop")],
        {"logprobs": True, "only": ["completions"]},
    ),
    "cached": (
        [_o("a", n=1, cached_tokens=3), _o("", n=1, finish="stop", cached_tokens=4)],
        {},
    ),
    "empty": ([_o("", n=0, finish="stop")], {}),
    "no_outputs": ([], {}),
    "engine_error": ([_o("par", n=1), dict(error="boom")], {}),
    "timeout": ([_o("par", n=1), _o("", n=1, finish="timeout")], {}),
    "json_schema": (
        [_o('{"a":', n=1), _o("1}", n=2), _o("", n=2, finish="stop")],
        {"json_schema": {"type": "object", "properties": {"a": {"type": "integer"}}}},
    ),
}


class _Engine:
    _tokenizer = None
    tokenizer = None

    def __init__(self, outputs):
        self._outputs = outputs

    async def generate_stream(self, **kwargs):
        for kw in self._outputs:
            if "error" in kw:
                yield RequestOutput(request_id="t", error=kw["error"])
                return
            yield RequestOutput(request_id="t", **kw)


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

    req = chat.ChatCompletionRequest(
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

    req = anthropic.AnthropicMessagesRequest(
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

    req = responses.ResponsesRequest(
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

    req = completions.CompletionRequest(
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
        return
    want = _golden()[key]
    assert got == want
