"""Cache expiry, the disk reserve and the video download cap change what happens (B-172)."""

from __future__ import annotations

import asyncio
import os
import time

import pytest

from yunshu_engine import netguard, settings
from yunshu_engine.apc import cache_report, disk_budget
from yunshu_engine.apc.fingerprint import checkpoint_fingerprint
from yunshu_engine.engine_media import MediaMixin


@pytest.fixture
def aged_cache(tmp_path, monkeypatch):
    """An APC directory with one namespace last used ten days ago."""
    root = tmp_path / "apc"
    ns = root / "model-ns"
    model = tmp_path / "model"
    model.mkdir()
    (model / "config.json").write_text("{}")
    disk_budget.write_marker(
        ns, str(model), checkpoint_fingerprint(model, digest_size=8)
    )
    old = time.time() - 10 * 86400
    for p in (ns / disk_budget.MARKER, ns):
        os.utime(p, (old, old))
    monkeypatch.setenv("YUNSHU_APC_DISK", "1")
    monkeypatch.setenv("YUNSHU_APC_DISK_DIR", str(root))
    settings.clear_overrides()
    return root


@pytest.mark.parametrize(("days", "stale"), [("30", []), ("5", ["model-ns"])])
def test_stale_days_decide_what_gc_calls_stale(aged_cache, monkeypatch, days, stale):
    monkeypatch.setenv("YUNSHU_CACHE_STALE_DAYS", days)
    (row,) = cache_report.scan_caches(False)
    assert row["stale_namespaces"] == stale


def test_the_free_space_reserve_shrinks_what_the_cache_may_hold(
    aged_cache, monkeypatch
):
    monkeypatch.setenv("YUNSHU_APC_DISK_GB", "1")
    monkeypatch.setenv("YUNSHU_CACHE_RESERVE_PCT", "0")
    monkeypatch.setenv("YUNSHU_CACHE_RESERVE_GB", "0")
    (free,) = cache_report.scan_caches(False)
    assert free["effective_cap_bytes"] == 1 << 30
    monkeypatch.setenv(
        "YUNSHU_CACHE_RESERVE_GB", "1000000"
    )  # more than any volume has free
    (kept,) = cache_report.scan_caches(False)
    assert kept["effective_cap_bytes"] == 0


def test_video_download_cap(monkeypatch):
    seen = []

    async def download(url, path, *, max_bytes, **kwargs):
        seen.append(max_bytes)

    monkeypatch.setattr(netguard, "download_to_file", download)
    fake = type("E", (), {"_register_temp_file": lambda self, path: None})()
    monkeypatch.setenv("YUNSHU_MEDIA_MAX_VIDEO_BYTES", "12345")
    path = asyncio.run(MediaMixin._download_video(fake, "https://example.com/a.mp4"))
    assert seen == [12345]
    os.unlink(path)
