"""Realtime response.create per-response overrides, through the real WebSocket route.

The per-response cap is `max_response_output_tokens` (the session field's name), coerced the way
session.update coerces it ("inf" must not reach the engine as a string); a non-numeric per-response
temperature falls back to the session's instead of failing the turn."""

from __future__ import annotations

from tests.support.realtime_world import ScriptedEngine, realtime_world
from yunshu_gateway.realtime.session_config import (
    SessionConfig,
    _coerce_max_response_tokens,
)


def test_coerce_inf_and_none_to_large_cap():
    assert _coerce_max_response_tokens("inf", 4096) == (1 << 20)
    assert _coerce_max_response_tokens(None, 4096) == (1 << 20)


def test_coerce_numeric_string():
    assert _coerce_max_response_tokens("500", 4096) == 500


def test_coerce_garbage_falls_back():
    assert _coerce_max_response_tokens("high", 4096) == 4096
    assert _coerce_max_response_tokens([], 4096) == 4096


def test_coerce_passthrough_int():
    assert _coerce_max_response_tokens(300, 4096) == 300


def test_session_update_coerces_and_rejects():
    cfg = SessionConfig()
    base = cfg.max_response_output_tokens
    cfg.update({"max_response_output_tokens": "inf"})
    assert cfg.max_response_output_tokens == (1 << 20)
    cfg.update({"max_response_output_tokens": "garbage"})
    assert cfg.max_response_output_tokens == (1 << 20)
    cfg.update({"max_response_output_tokens": 256})
    assert cfg.max_response_output_tokens == 256
    assert base == 4096


def test_response_create_cap_reaches_the_engine(monkeypatch):
    engine = ScriptedEngine()
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("hi")
        sock.respond(modalities=["text"], max_response_output_tokens=300)
        sock.respond(modalities=["text"], max_response_output_tokens="inf")
        sock.respond(modalities=["text"])
    caps = [c["max_tokens"] for c in engine.calls]
    # a per-response cap wins, "inf" is a number by the time the engine sees it, and no cap uses the session's
    assert caps == [300, 1 << 20, 4096]
    assert all(isinstance(c, int) for c in caps)


def test_response_create_bad_temperature_falls_back_and_good_one_applies(monkeypatch):
    engine = ScriptedEngine()
    with realtime_world(engine, monkeypatch) as sock:
        sock.say("hi")
        events = sock.respond(modalities=["text"], temperature="high")
        sock.respond(modalities=["text"], temperature=0.25)
    assert events[-1]["response"]["status"] == "completed"
    assert isinstance(engine.calls[0]["temperature"], float)
    assert engine.calls[1]["temperature"] == 0.25
