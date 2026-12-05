"""/debug/ssd-cache reports the SSD tier of the prefix cache (APC); it read a prefix cache the engines no longer have and
answered ``active: false`` for every deployment."""

import asyncio
from types import SimpleNamespace

from yunshu_gateway.routers import monitoring


def _call(monkeypatch, engines):
    monkeypatch.setattr(monitoring, "_check_permission", lambda request: None)
    monkeypatch.setattr(monitoring, "_collect_engines", lambda registry: engines)
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(registry=None)))
    return asyncio.run(monitoring.ssd_cache_stats(request))


def test_reports_the_apc_disk_tier(monkeypatch):
    snap = {
        "disk_bytes": 5,
        "disk_max_bytes": 100,
        "disk_pending_bytes": 0,
        "disk_hits": 2,
        "disk_writes": 3,
    }
    engine = SimpleNamespace(apc_snapshot=lambda: snap)
    out = _call(monkeypatch, [("m", engine)])
    assert out["active"] is True
    assert out["models"][0]["model_id"] == "m" and out["models"][0]["disk_bytes"] == 5


def test_inactive_without_an_apc_disk_tier(monkeypatch):
    assert _call(monkeypatch, [("m", SimpleNamespace(apc_snapshot=lambda: None))]) == {
        "active": False
    }
