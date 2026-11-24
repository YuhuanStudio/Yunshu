"""Shared helpers of test_realtime_gaps.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import realtime as rt


def _session(dialect="ga"):
    ws = MagicMock()
    sent: list[dict] = []

    async def send_json(ev):
        sent.append(ev)

    ws.send_json = AsyncMock(side_effect=send_json)
    s = rt.RealtimeSession(ws, registry(), dialect=dialect)
    s._resolve_engine = lambda: None  # type: ignore[method-assign]
    return s, sent
