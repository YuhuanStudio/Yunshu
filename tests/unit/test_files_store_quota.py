"""The Files store keeps the cache's free-space reserve: an upload cannot take the disk under it."""

from collections import namedtuple

import pytest

from yunshu_engine import settings
from yunshu_gateway.files_store import FileStore, FileStoreError

_Usage = namedtuple("_Usage", "total used free")


@pytest.fixture(autouse=True)
def _settings():
    settings.clear_overrides()
    yield
    settings.clear_overrides()


def _disk(monkeypatch, total_gb, free_gb):
    gib = 1 << 30
    monkeypatch.setattr(
        "shutil.disk_usage",
        lambda p: _Usage(total_gb * gib, (total_gb - free_gb) * gib, free_gb * gib),
    )


def test_put_is_refused_when_it_would_take_the_volume_under_the_reserve(
    tmp_path, monkeypatch
):
    # reserve = max(10% = 100 GiB, 20 GiB); pinned, so a host-level override (m3run sets 3%) does not change the case
    monkeypatch.setenv("YUNSHU_CACHE_RESERVE_PCT", "10")
    monkeypatch.setenv("YUNSHU_CACHE_RESERVE_GB", "20")
    _disk(monkeypatch, total_gb=1000, free_gb=100)
    store = FileStore(tmp_path, 512 << 20)
    with pytest.raises(FileStoreError) as ei:
        store.put(b"x" * 10, "a.txt", "assistants")
    assert ei.value.status == 507 and ei.value.code == "insufficient_storage"
    # 100 GiB free, 100 GiB reserve, 10 bytes incoming: 10 bytes short, reported as at least 1 byte (MiB in the text)
    assert (
        ei.value.needed_bytes == 10 and "more free space is needed" in ei.value.message
    )
    assert list(tmp_path.glob("**/*.bin")) == []


def test_put_works_with_room_above_the_reserve(tmp_path, monkeypatch):
    _disk(monkeypatch, total_gb=1000, free_gb=300)
    store = FileStore(tmp_path, 512 << 20)
    assert store.put(b"hello", "a.txt", "assistants")["bytes"] == 5


def test_a_zero_reserve_switches_the_check_off(tmp_path, monkeypatch):
    _disk(monkeypatch, total_gb=1000, free_gb=1)
    settings.set_override("YUNSHU_CACHE_RESERVE_PCT", 0.0)
    settings.set_override("YUNSHU_CACHE_RESERVE_GB", 0.0)
    assert FileStore(tmp_path, 512 << 20).put(b"hello", "a.txt", "assistants")["id"]
