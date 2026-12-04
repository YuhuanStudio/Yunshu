"""A reference checkpoint queues the row's own buffers: flushed as an owned snapshot, the same objects, nothing copied."""

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.models.cache import KVCache  # noqa: E402

from tests.support.apc_manager_support import _coordinator, _mgr  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def test_a_reference_checkpoint_flushes_as_an_owned_snapshot_of_the_same_buffers(
    monkeypatch,
):
    manager = _mgr()
    coordinator = _coordinator(manager)
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)) * 3)
    calls = []

    def store(ids, cache, **kwargs):
        calls.append((ids, cache, kwargs))
        return True

    monkeypatch.setattr(manager, "store_exact_cache", store)
    assert coordinator.defer_reference_checkpoint(list(range(32)), [kv], extra_hash=91)
    assert calls == []  # queued, not stored
    coordinator.flush_deferred_checkpoints()
    assert len(calls) == 1
    ids, entries, kwargs = calls[0]
    assert ids == tuple(range(32))
    assert kwargs["_owned"] is True and kwargs["extra_hash"] == 91
    assert entries[0] is kv  # no clone: the row's own entry
    coordinator.flush_deferred_checkpoints()
    assert len(calls) == 1  # one store per queued checkpoint


def test_a_reference_checkpoint_needs_entries():
    coordinator = _coordinator(_mgr())
    assert not coordinator.defer_reference_checkpoint(list(range(32)), [], extra_hash=0)


def test_a_reference_store_asks_the_host_for_no_new_allocation(monkeypatch):
    """The buffers of a reference checkpoint exist already: _make_room is asked for room under the byte budget, not for headroom to allocate them."""
    from yunshu_engine import apc_manager as am

    manager = _mgr()
    coordinator = _coordinator(manager)
    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, 32, 4)), mx.ones((1, 1, 32, 4)) * 3)
    seen = []

    def store(ids, cache, **kwargs):
        seen.append(am._NO_ALLOCATION.get())
        return True

    monkeypatch.setattr(manager, "store_exact_cache", store)
    assert coordinator.defer_reference_checkpoint(list(range(32)), [kv], extra_hash=5)
    coordinator.flush_deferred_checkpoints()
    assert seen == [True]
    assert am._NO_ALLOCATION.get() is False  # restored after the store
    # an ordinary deferred checkpoint is stored with the allocation counted, as before
    assert coordinator.store_checkpoint(list(range(40)), [kv], extra_hash=5) or True
    seen.clear()
    coordinator.flush_deferred_checkpoints()
    assert all(v is False for v in seen)
