"""Byte golden of the non-streaming JSON bodies of the four generation routes.

``Engine.generate`` is faked with a fixed result per scenario; the response body (ids and timestamps normalised) must
equal the recorded golden. Recorded on the code before the shared output module (non-stream = a fold of the same
stream); regenerate only on an intended wire change: YUNSHU_REGEN_STREAM_GOLDEN=1.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.support.engine_stub import loaded_engine, result
from tests.support.gateway_registry import set_engine

GOLDEN = Path(__file__).parent.parent / "fixtures" / "nonstream_golden.json"
CALL = '<tool_call>{"name": "f", "arguments": {"x": 1}}</tool_call>'
SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}}}

SCENARIOS: dict[str, tuple[dict, dict]] = {
    "text": (result("Hello there", 5, 3), {}),
    "length": (result("abc", 5, 3, finish_reason="length"), {}),
    "think": (result("<think>hm</think>answer", 5, 4, reasoning_tokens=1), {}),
    "tool_call": (result("Sure. " + CALL, 5, 6), {"tools": True}),
    "tool_only": (result(CALL, 5, 5), {"tools": True}),
    "stop_hit": (
        result("one two", 5, 2, stopped_by_stop_sequence=True, matched_stop="END"),
        {"stop": ["END"]},
    ),
    "cached": (result("a", 5, 1, cached_tokens=4), {}),
    "empty": (result("", 5, 0), {}),
    "timeout": (result("par", 5, 1, finish_reason="timeout"), {}),
}

_NORM = [
    (
        re.compile(r"(chatcmpl|cmpl|resp|msg|rs|fc|call|toolu)[-_][0-9A-Za-z]{8,}"),
        r"\1-ID",
    ),
    (re.compile(r'"(created|created_at|completed_at)": ?\d+(\.\d+)?'), r'"\1": 0'),
]


def _strip_ext(obj):
    """x_yunshu carries clocks and request ids: pin its key names, not its values."""
    if isinstance(obj, dict):
        return {
            k: (sorted(v) if k == "x_yunshu" and isinstance(v, dict) else _strip_ext(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_strip_ext(v) for v in obj]
    return obj


def _norm(obj) -> str:
    obj = _strip_ext(obj)
    blob = json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=False)
    for rx, rep in _NORM:
        blob = rx.sub(rep, blob)
    return blob


def _bodies(opts: dict) -> dict[str, tuple[str, dict]]:
    tools = opts.get("tools")
    stop = opts.get("stop")
    fn = {"type": "function", "function": {"name": "f", "parameters": SCHEMA}}
    chat = {"messages": [{"role": "user", "content": "q"}], "max_tokens": 32}
    if tools:
        chat["tools"] = [fn]
    if stop:
        chat["stop"] = stop
    resp = {"input": "q", "max_output_tokens": 32}
    if tools:
        resp["tools"] = [{"type": "function", "name": "f", "parameters": SCHEMA}]
    if stop:
        resp["stop"] = stop
    anth = {"messages": [{"role": "user", "content": "q"}], "max_tokens": 32}
    if tools:
        anth["tools"] = [{"name": "f", "description": "d", "input_schema": SCHEMA}]
    if stop:
        anth["stop_sequences"] = stop
    comp = {"prompt": "q", "max_tokens": 32}
    if stop:
        comp["stop"] = stop
    out = {
        "chat": ("/v1/chat/completions", chat),
        "responses": ("/v1/responses", resp),
        "anthropic": ("/v1/messages", anth),
    }
    if not tools:
        out["completions"] = ("/v1/completions", comp)
    return out


def _cells():
    for scenario, (_, opts) in sorted(SCENARIOS.items()):
        for router in sorted(_bodies(opts)):
            yield router, scenario


def _record(router: str, scenario: str, monkeypatch) -> dict:
    gen, opts = SCENARIOS[scenario]
    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "true")
    engine = loaded_engine("m")

    async def fake_generate(*a, **k):
        return dict(gen)

    engine.generate = fake_generate  # type: ignore[method-assign]
    set_engine(engine)
    try:
        from yunshu_gateway.main import create_app

        path, body = _bodies(opts)[router]
        r = TestClient(create_app(), raise_server_exceptions=False).post(
            path, json={"model": "m", **body}
        )
        return {"status": r.status_code, "body": _norm(r.json())}
    finally:
        set_engine(None)


@pytest.mark.parametrize(("router", "scenario"), list(_cells()))
def test_nonstream_body_equals_golden(router, scenario, monkeypatch):
    got = _record(router, scenario, monkeypatch)
    key = f"{router}/{scenario}"
    data = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
    if os.environ.get("YUNSHU_REGEN_STREAM_GOLDEN"):
        data[key] = got
        GOLDEN.write_text(json.dumps(data, indent=1, sort_keys=True) + "\n")
        print("GOLDEN-BEGIN", json.dumps({key: got}), "GOLDEN-END")
        return
    want = data[key]
    assert got["status"] == want["status"]
    assert got["body"].splitlines() == want["body"].splitlines()
