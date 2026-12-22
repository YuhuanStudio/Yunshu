"""An open log page must not hold a stopping server."""

from __future__ import annotations

import asyncio

from yunshu_gateway import event_hub
from yunshu_gateway.routers import admin_logs


class _Request:
    async def is_disconnected(self):
        return False


def test_log_stream_ends_when_the_server_stops(monkeypatch):
    monkeypatch.setattr(admin_logs, "_check_permission", lambda request, level: None)

    async def run():
        resp = await admin_logs.logs_stream(_Request(), level=None, q=None, since_id=0)
        event_hub.close_streams()
        async for _ in resp.body_iterator:
            pass

    try:
        asyncio.run(asyncio.wait_for(run(), 3))
    finally:
        event_hub._CLOSING.clear()
