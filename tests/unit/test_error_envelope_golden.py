"""Byte golden of the error answers of every generation route, recorded before the envelopes moved
onto the per-protocol tables over one classify(exc): status and body of each failure kind, stream
and non-stream, for chat, completions, Responses, Messages and Ollama. Regenerate only on an
intended wire change: YUNSHU_REGEN_STREAM_GOLDEN=1.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from tests.support.wire_harness import Script, ScriptedEngine, install
from yunshu_engine.memory_admission import MemoryAdmissionError, PromptTooLongError

GOLDEN = Path(__file__).parent.parent / "fixtures" / "error_envelope_golden.json"
_NORM = [
    (
        re.compile(r"(chatcmpl|cmpl|resp|msg|rs|fc|call|toolu)[-_][0-9A-Za-z]{8,}"),
        r"\1_ID",
    ),
    (
        re.compile(r'"(created|created_at|completed_at|failed_at)": ?[0-9.]+'),
        r'"\1": 0',
    ),
    (re.compile(r'"request_id": ?"[^"]*"'), '"request_id": "R"'),
    (
        re.compile(r'"(milestones_ms|durations_ms|offsets_ms)": ?\{[^{}]*\}'),
        r'"\1": {}',
    ),
    (
        re.compile(
            r'"([A-Za-z_]*_ms|[A-Za-z_]*_tps|[a-z_]*per_second|t0_wall|arrive|admit|done|first_token|last_token|prefill_start)": ?[0-9.eE+-]+'
        ),
        r'"\1": 0',
    ),
    (re.compile(r": yunshu-stats [^\n]*"), ": yunshu-stats"),
    (re.compile(r'"created_at": ?"[^"]+"'), '"created_at": "T"'),
]
MSG = [{"role": "user", "content": "hi"}]

ROUTES = {
    "chat": (
        "/v1/chat/completions",
        lambda s: {"model": "m", "messages": MSG, "stream": s},
    ),
    "completions": (
        "/v1/completions",
        lambda s: {"model": "m", "prompt": "hi", "stream": s},
    ),
    "responses": (
        "/v1/responses",
        lambda s: {"model": "m", "input": "hi", "stream": s},
    ),
    "messages": (
        "/v1/messages",
        lambda s: {"model": "m", "max_tokens": 8, "messages": MSG, "stream": s},
    ),
}
FAILURES = {
    "memory_error": lambda: MemoryError("oom"),
    "memory_admission": lambda: MemoryAdmissionError("would not fit"),
    "prompt_too_long": lambda: PromptTooLongError(900, 100),
    "runtime_error": lambda: RuntimeError("secret detail"),
}


class _Raising(ScriptedEngine):
    exc = None

    async def generate(self, *a, **kw):
        raise self.exc

    async def generate_stream(self, *a, **kw):
        raise self.exc
        yield  # pragma: no cover


def _same(got: dict, want: dict) -> None:
    if got == want:
        return
    a, b = want["body"], got["body"]
    i = next(
        (k for k, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
        min(len(a), len(b)),
    )
    raise AssertionError(
        f"status {want['status']} -> {got['status']}; first body difference at {i}:\n"
        f"golden: {a[max(0, i - 100) : i + 100]!r}\ngot:    {b[max(0, i - 100) : i + 100]!r}"
    )


def _norm(text: str) -> str:
    for rx, rep in _NORM:
        text = rx.sub(rep, text)
    return text


def _cells():
    for route in ROUTES:
        for fail in FAILURES:
            for stream in (False, True):
                yield route, fail, stream
        for stream in (False, True):
            yield route, "engine_error", stream


def _run(monkeypatch, route, fail, stream):
    client, eng = install(monkeypatch, Script(pieces=["a", "b"], error_after=1))
    if fail != "engine_error":
        eng.__class__ = _Raising
        eng.exc = FAILURES[fail]()
    path, body = ROUTES[route]
    r = client.post(path, json=body(stream))
    return {"status": r.status_code, "body": _norm(r.text)}


@pytest.mark.parametrize("route,fail,stream", list(_cells()))
def test_error_answer_equals_golden(monkeypatch, route, fail, stream):
    key = f"{route}/{fail}/{'stream' if stream else 'json'}"
    got = _run(monkeypatch, route, fail, stream)
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        print("GOLDEN-BEGIN", json.dumps({key: got}), "GOLDEN-END")
    _same(got, json.loads(GOLDEN.read_text())[key])


@pytest.mark.parametrize("fail", [*FAILURES, "engine_error"])
@pytest.mark.parametrize("stream", [False, True])
def test_ollama_error_answer_equals_golden(monkeypatch, fail, stream):
    client, eng = install(monkeypatch, Script(pieces=["a", "b"], error_after=1))
    if fail != "engine_error":
        eng.__class__ = _Raising
        eng.exc = FAILURES[fail]()
    r = client.post("/api/chat", json={"model": "m", "messages": MSG, "stream": stream})
    got = {"status": r.status_code, "body": _norm(r.text)}
    key = f"ollama/{fail}/{'stream' if stream else 'json'}"
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        print("GOLDEN-BEGIN", json.dumps({key: got}), "GOLDEN-END")
    _same(got, json.loads(GOLDEN.read_text())[key])
