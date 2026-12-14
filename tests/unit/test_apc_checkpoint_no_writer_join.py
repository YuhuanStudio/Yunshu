"""An immediate checkpoint store does not wait for queued SSD writes (it stalled first tokens 3-13 s at 100K+ context)."""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _coordinator, _mgr  # noqa: E402
from yunshu_engine import apc_manager  # noqa: E402


class _Disk:
    def __init__(self):
        self.flushes = []

    def flush(self):
        self.flushes.append(apc_manager._ADMISSION.get())


def _setup(monkeypatch, room):
    import mlx_vlm.apc as upstream

    manager = _mgr()
    coordinator = _coordinator(manager)
    coordinator.defer_checkpoint_stores = False
    disk = _Disk()
    manager.disk = disk
    monkeypatch.setattr(upstream, "_prompt_cache_is_batch_shaped", lambda _c: True)
    monkeypatch.setattr(upstream, "snapshot_prompt_cache_row", lambda *a, **k: [])
    monkeypatch.setattr(manager, "store_exact_cache", lambda *a, **k: True)

    def make_room(*a, **k):
        if not room(disk):
            manager.stats.memory_skips += 1
            return False
        return True

    monkeypatch.setattr(manager, "_make_room", make_room)
    monkeypatch.setattr(coordinator, "store_declines", lambda *a, **k: False)
    monkeypatch.setattr(coordinator, "_request_state", lambda ids: (None, None))
    return coordinator, disk


def test_store_checkpoint_flush_is_fenced_when_memory_fits(monkeypatch):
    coordinator, disk = _setup(monkeypatch, lambda d: True)
    assert coordinator.store_checkpoint(list(range(32)), [object()], extra_hash=1)
    assert disk.flushes == [
        True
    ]  # under the admission fence SpillDiskStore.flush returns without joining


def test_store_checkpoint_joins_the_writer_only_when_memory_refused(monkeypatch):
    coordinator, disk = _setup(
        monkeypatch, lambda d: bool(d.flushes) and d.flushes[-1] is False
    )
    assert coordinator.store_checkpoint(list(range(32)), [object()], extra_hash=1)
    assert disk.flushes == [True, False]


def _admit(monkeypatch, *, held, headroom, reserve=100):
    manager = _mgr()
    disk = _Disk()
    disk.pending_bytes = held
    manager.disk = disk
    manager.memory_reserve_bytes = 0
    monkeypatch.setattr(manager, "_make_room", lambda *a, **k: False)
    monkeypatch.setattr(manager, "_memory_headroom", lambda: headroom)
    return manager, disk, manager.prepare_prefill(reserve)


def test_prepare_prefill_does_not_join_the_writer_when_the_join_cannot_make_room(
    monkeypatch,
):
    # the writer holds 10 bytes; the reserve is 100 and 0 are free: joining frees at most 10
    _, disk, ready = _admit(monkeypatch, held=10, headroom=0)
    assert not ready
    assert disk.flushes == [True]  # only the fenced first attempt


def test_prepare_prefill_joins_the_writer_when_that_could_make_room(monkeypatch):
    _, disk, ready = _admit(monkeypatch, held=100, headroom=0)
    assert not ready
    assert disk.flushes == [True, False]


def test_prepare_prefill_does_not_join_the_writer_when_only_the_cache_budget_refused(
    monkeypatch,
):
    # free memory already covers the reserve: the refusal is the cache's own byte budget, which the round driver does not
    # act on, so joining the writer (production 12-11 12:45-13:21: 2.3-2.5 s each) would only freeze the MLX thread
    _, disk, ready = _admit(monkeypatch, held=100, headroom=100)
    assert not ready
    assert disk.flushes == [True]
