"""An open log page must not hold a stopping server, and the usage flush writes a copy of the live counters."""

from __future__ import annotations

import asyncio
import time

from yunshu_gateway import event_hub
from yunshu_gateway.routers import admin_logs
from yunshu_gateway.security.quota import QuotaLedger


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


def test_flush_writes_a_copy(tmp_path):
    ledger = QuotaLedger(tmp_path / "usage.json", lambda: {"k"})
    ledger.ensure(["k"])
    st = ledger._state["k"]
    today = time.strftime("%Y-%m-%d", time.gmtime())
    st.days = {today: {"requests": 1}}
    st.buckets = [[1, 1, 1]]
    written = []
    ledger._write = lambda path, payload: written.append(payload)
    ledger.flush(force=True)
    row = written[0]["keys"]["k"]
    assert row["days"] is not st.days and row["days"][today] is not st.days[today]
    assert row["buckets"] is not st.buckets and row["buckets"][0] is not st.buckets[0]
