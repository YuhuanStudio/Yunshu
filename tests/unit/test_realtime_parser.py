"""Realtime builds its generation through the shared canonical request (wire/parsers/realtime.py)."""

from __future__ import annotations

import pathlib

from yunshu_gateway.realtime.session_config import SessionConfig
from yunshu_gateway.wire.parsers import realtime as parser
from yunshu_gateway.wire.request import to_engine_kwargs

ROOT = pathlib.Path(__file__).resolve().parents[2] / "python" / "yunshu_gateway"


def test_session_defaults_and_per_response_overrides():
    s = SessionConfig()
    creq = parser.parse(
        s,
        {"max_response_output_tokens": "inf", "temperature": "hot", "stop": ["x"]},
        model_path=None,
    )
    assert creq.max_tokens == 1 << 20
    assert creq.temperature == s.temperature  # non-numeric override falls back
    assert creq.stop == ["x"]
    kw = to_engine_kwargs(creq)
    assert kw["max_tokens"] == 1 << 20


def test_explicit_sampling_only():
    s = SessionConfig()
    creq = parser.parse(s, {"temperature": 0.25}, model_path=None)
    assert creq.temperature == 0.25


def test_session_builds_no_request_by_hand():
    src = (ROOT / "realtime" / "session.py").read_text()
    assert "CanonicalRequest(" not in src
    assert "realtime_parser.parse(" in src
