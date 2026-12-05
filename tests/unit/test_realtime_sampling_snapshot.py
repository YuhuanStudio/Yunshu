"""A session.update landing during a response's opening sends must not change that response's sampling."""

from __future__ import annotations

import asyncio
import contextlib

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime import session as rt
from yunshu_gateway.realtime.session import RealtimeSession


class _StopError(Exception):
    pass


def test_sampling_is_read_before_the_opening_sends(monkeypatch):
    s = RealtimeSession.__new__(RealtimeSession)
    s.registry = registry()
    s._response_item_open = False
    s._active_response = None
    s.session = rt.SessionConfig() if hasattr(rt, "SessionConfig") else s.session
    s.session.temperature = 0.1
    s._build_messages = lambda **k: [{"role": "user", "content": "hi"}]
    s._resolve_engine = lambda: object()
    seen = {}

    async def send(ev):
        if ev.get("type") == "response.output_item.added":
            s.session.temperature = 1.9  # session.update arrives during this await

    s.send_event = send

    def parse(session, config, **kw):
        seen["temperature"] = session.temperature
        raise _StopError

    monkeypatch.setattr(rt.realtime_parser, "parse", parse)
    monkeypatch.setattr(rt.response_omni, "_omni_realtime_active", lambda reg: False)
    with contextlib.suppress(_StopError):
        asyncio.run(s._generate_response("r", "i", ["text"], {}))
    assert seen["temperature"] == 0.1
