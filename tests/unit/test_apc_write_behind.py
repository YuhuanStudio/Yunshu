"""APC write-behind: a stored checkpoint reaches the SSD without close() (crash-durable)."""

import threading

import pytest

mx = pytest.importorskip("mlx.core")


from tests.support.apc_write_behind_support import (  # noqa: E402,F401
    _cache,
    _disk_mgr,
    _files,
    _ids,
)
from yunshu_engine.apc_manager import SpillDiskStore, YunshuAPCManager  # noqa: E402,F401


def test_stored_checkpoint_reaches_disk_without_close(tmp_path):
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.begin_request()
    assert m.store_exact_cache(_ids(2000), _cache(96))
    m.disk.flush()  # waits for the writer thread only; no close(), no eviction
    assert len(_files(tmp_path)) == 1


def test_default_keeps_evict_only_behaviour(tmp_path):
    m = _disk_mgr(tmp_path)
    m.begin_request()
    m.store_exact_cache(_ids(2000), _cache(96))
    m.disk.flush()
    assert _files(tmp_path) == []


def test_write_is_scheduled_not_inline(tmp_path):
    m = _disk_mgr(tmp_path, persist_on_store=True)
    gate, started = threading.Event(), threading.Event()
    real = m.disk._write_payload

    def slow(shard_id, hashes, payload):
        started.set()
        gate.wait(10)
        return real(shard_id, hashes, payload)

    m.disk._write_payload = slow
    m.begin_request()
    assert m.store_exact_cache(
        _ids(2000), _cache(96)
    )  # returns while the writer is blocked
    assert started.wait(5)
    assert _files(tmp_path) == []
    gate.set()
    m.disk.flush()
    assert len(_files(tmp_path)) == 1


def test_restart_finds_the_entry_after_a_kill(tmp_path):
    ids = _ids(2000)
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.begin_request()
    m.store_exact_cache(ids, _cache(96))
    m.disk.flush()
    # SIGKILL: the first manager is never closed
    fresh = _disk_mgr(tmp_path)
    cache, n = fresh.lookup_exact_cache(ids + [9, 9])
    assert n == 96 and cache is not None
    assert fresh.take_lookup(98, 96).tier == "ssd"
    fresh.close()


def test_half_written_file_is_ignored_on_restart(tmp_path):
    ids = _ids(2000)
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.begin_request()
    m.store_exact_cache(ids, _cache(96))
    m.disk.flush()
    (real,) = list(tmp_path.rglob("*.safetensors"))
    # a crash mid-write leaves a temp file that was never renamed; make it a truncated copy
    stray = real.with_name("exact-deadbeef.1-2.safetensors")
    stray.write_bytes(real.read_bytes()[:40])
    other = _disk_mgr(tmp_path)
    cache, n = other.lookup_exact_cache(_ids(9000) + [1])
    assert n == 0 and cache is None
    cache, n = other.lookup_exact_cache(ids + [9, 9])
    assert n == 96  # the complete entry still loads
    other.close()


def test_close_does_not_write_a_persisted_entry_twice(tmp_path):
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.begin_request()
    m.store_exact_cache(_ids(2000), _cache(96))
    m.disk.flush()
    (path,) = list(tmp_path.rglob("*.safetensors"))
    before = path.stat().st_mtime_ns
    writes = []
    real = type(m.disk)._write_payload_impl
    m.disk._write_payload_impl = lambda *a: writes.append(a) or real(m.disk, *a)
    m.close()
    assert writes == []
    assert path.stat().st_mtime_ns == before


def test_disk_budget_still_gates_the_write(tmp_path):
    m = _disk_mgr(tmp_path, persist_on_store=True)

    class Deny:
        def allow_write(self, size):
            return False

        def record_failure(self, e):
            raise AssertionError

        def note_written(self, path):
            raise AssertionError

    m.disk.budget = Deny()
    m.begin_request()
    assert m.store_exact_cache(_ids(2000), _cache(96))
    m.disk.flush()
    assert (
        _files(tmp_path) == []
    )  # cap / free-space reserve refused it; the request is unaffected


def test_full_queue_postpones_instead_of_writing_inline(tmp_path):
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.disk.queue_max_bytes = 1  # no room
    m.disk._pending_bytes = 1  # and a write already queued: a full queue
    m.begin_request()
    assert m.store_exact_cache(_ids(2000), _cache(96))
    m.disk.flush()
    assert _files(tmp_path) == []
    m.disk._pending_bytes = 0
    m.close()  # close() still persists it
    assert len(_files(tmp_path)) == 1


def test_a_checkpoint_larger_than_the_queue_goes_alone_into_an_empty_one(tmp_path):
    """A 32K checkpoint is over the 1 GiB default queue bound: it must still reach the SSD without close()."""
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.disk.queue_max_bytes = 1  # smaller than any checkpoint
    m.begin_request()
    assert m.store_exact_cache(_ids(2000), _cache(96))
    m.disk.flush()
    assert len(_files(tmp_path)) == 1  # written behind, no close()
    assert m.disk.queue_max_bytes == 1  # the configured bound is restored


def test_store_does_not_wait_for_a_file_being_written(tmp_path):
    """Upstream joins the writer queue at the start of every store; a flush of several
    checkpoints then waited out each file's disk write (the first decode step's prelude)."""
    m = _disk_mgr(tmp_path, persist_on_store=True)
    gate, started = threading.Event(), threading.Event()
    real = m.disk._write_payload_impl

    def slow(shard_id, hashes, payload):
        started.set()
        gate.wait(120)
        return real(shard_id, hashes, payload)

    m.disk._write_payload_impl = slow
    m.begin_request()
    assert m.store_exact_cache(_ids(2000), _cache(96))
    assert started.wait(30)  # file one is being written (and held)
    # "must not wait for it" is an ordering fact, not a stopwatch: the call returns while the writer is still held (a call that
    # waited would block until the 120 s gate timeout and fail the 60 s join)
    out: list = []
    th = threading.Thread(
        target=lambda: out.append(m.store_exact_cache(_ids(5000), _cache(96)))
    )
    th.start()
    th.join(60)
    assert not th.is_alive() and out == [True] and not gate.is_set()
    gate.set()
    m.disk.flush()  # outside an admission, flush still waits for the writer
    assert len(_files(tmp_path)) == 2


def test_close_writes_every_stored_checkpoint(tmp_path):
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.begin_request()
    for base in (2000, 5000):
        assert m.store_exact_cache(_ids(base), _cache(96))
    m.close()
    assert len(_files(tmp_path)) == 2


@pytest.mark.parametrize("room", [True, False])
def test_prefill_only_waits_for_writer_when_memory_admission_needs_it(
    tmp_path, monkeypatch, room
):
    """A ready RAM/standing hit must not join an unrelated checkpoint's SSD write.

    Keep the upstream byte reservation and pressure retry: queued tensors are live
    memory until the writer releases them, so a failed first admission still flushes.
    """
    from mlx_vlm.apc import DiskBlockStore

    m = _disk_mgr(tmp_path)
    calls = []

    def flush(_disk):
        calls.append("flush")

    def make_room():
        calls.append(("admit", m._prefill_reserve_bytes))
        return room or "flush" in calls

    with monkeypatch.context() as patch:
        patch.setattr(DiskBlockStore, "flush", flush)
        patch.setattr(m, "_make_room", make_room)
        # the writer holds queued tensors: only then can the retry's join make room
        patch.setattr(type(m.disk), "pending_bytes", property(lambda _d: 1 << 30))
        # ... and the machine is short of the reserve (not only the cache's own byte budget)
        patch.setattr(m, "_memory_headroom", lambda: m.memory_reserve_bytes)
        assert m.prepare_prefill(123)
        expected = [("admit", 123)]
        if not room:
            expected += ["flush", ("admit", 123)]
        assert calls == expected
        # Explicit durability barriers outside admission continue to join the writer.
        m.disk.flush()
        assert calls[-1] == "flush"
    m.close()


def test_a_postponed_checkpoint_is_written_when_the_writer_goes_idle(tmp_path):
    """Flash-Next 65K restart: the final checkpoint found the queue busy (the head file) and, with nothing stored after
    it, stayed unqueued until close(); a SIGKILL then left only the head. The writer finishing a file queues it."""
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.disk.queue_max_bytes = (
        1  # every checkpoint is larger than the queue: one at a time, alone
    )
    gate, started = threading.Event(), threading.Event()
    real = m.disk._write_payload

    def slow(shard_id, hashes, payload):
        started.set()
        gate.wait(10)
        return real(shard_id, hashes, payload)

    m.disk._write_payload = slow
    m.begin_request()
    assert m.store_exact_cache(
        _ids(2000), _cache(96)
    )  # head-like: takes the empty queue
    assert started.wait(5)
    assert m.store_exact_cache(
        _ids(5000, 160), _cache(160)
    )  # the queue is busy: postponed
    assert len(m._unpersisted) == 1
    gate.set()
    for _ in range(100):  # the writer thread drains the postponed entry itself
        m.disk.flush()
        if len(_files(tmp_path)) == 2:
            break
        threading.Event().wait(0.05)
    assert len(_files(tmp_path)) == 2 and not m._unpersisted  # without close()


def _owned_cache(n: int, capacity: int, *, lazy: bool = True):
    """A row's own buffers: capacity past the offset, built on a stream of this thread (the generation
    stream) and, as in the served path, not necessarily evaluated when the snapshot is queued."""
    from mlx_vlm.models.cache import KVCache

    kv = KVCache()
    with mx.stream(_GEN_STREAM):
        kv.keys = mx.zeros((1, 1, capacity, 4)) + 1
        kv.values = mx.zeros((1, 1, capacity, 4)) + 2
    if not lazy:
        mx.eval(kv.keys, kv.values)
    kv.offset = n
    return [kv]


_GEN_STREAM = mx.new_thread_local_stream(mx.default_device())


@pytest.mark.parametrize("capacity", [256, 96])
def test_owned_snapshot_reaches_disk(tmp_path, capacity):
    """An owned snapshot queues the row's own buffers. The writer thread cannot evaluate a graph of the
    generating thread's stream ('There is no Stream(gpu, N) in current thread'): every store of an owned
    snapshot failed its SSD write until the queued payload was evaluated on the producer."""
    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.begin_request()
    assert m.store_exact_cache(_ids(2000), _owned_cache(96, capacity), _owned=True)
    m.disk.flush()
    assert len(_files(tmp_path)) == 1
    fresh = _disk_mgr(tmp_path)
    cache, n = fresh.lookup_exact_cache(_ids(2000) + [9, 9])
    assert n == 96 and cache is not None
    assert cache[0].keys[..., :96, :].sum().item() == 96 * 4
    fresh.close()
    m.close()


def test_detach_for_writer_slices_a_view_and_evaluates():
    from yunshu_engine.apc_manager import detach_for_writer

    (kv,) = _owned_cache(96, 256)
    (out,) = detach_for_writer([kv])
    assert out is not kv and out.offset == 96 and out.keys.shape[-2] == 96
    exact = _owned_cache(96, 96)
    (held,) = detach_for_writer(
        exact
    )  # nothing to slice: still the writer's own cell, never the row's
    assert held is not exact[0] and held.offset == 96 and held.keys.shape[-2] == 96


def test_arrays_of_finds_a_subclass_extra_arrays():
    # Qwen4's QSAKVCache is a KVCache subclass with block summaries beside keys and values: the first fix
    # evaluated only exact KVCache entries and production kept failing its SSD writes
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.apc_manager import _arrays_of

    class Summaries(KVCache):
        pass

    (kv,) = _owned_cache(96, 96)
    c = Summaries()
    c.keys, c.values, c.offset = kv.keys, kv.values, 96
    c.summary = kv.keys[..., :8, :] * 2  # a lazy node of this thread
    c.blocks = [kv.values[..., :4, :] + 1]
    found = _arrays_of(c)
    assert any(x is c.summary for x in found) and any(x is c.blocks[0] for x in found)


def test_a_postponed_owned_snapshot_is_drained_by_another_thread(tmp_path):
    """A full queue postpones an owned snapshot; the writer thread's idle hook queues it later. That hook
    cannot evaluate the generation stream's graph, so the entry is evaluated when it is stored (production:
    'draining postponed writes failed', and every eviction then wrote the entry inline)."""
    import threading

    m = _disk_mgr(tmp_path, persist_on_store=True)
    m.disk.queue_max_bytes = 1
    m.disk._pending_bytes = 1  # a full queue: the store postpones the entry
    m.begin_request()
    assert m.store_exact_cache(_ids(2000), _owned_cache(96, 256), _owned=True)
    m.disk.flush()
    assert _files(tmp_path) == []
    m.disk._pending_bytes = 0
    errors: list = []

    def drain():
        try:
            with m._persist_lock:
                m._drain_unpersisted_locked(m.disk)
        except Exception as e:  # pragma: no cover - the failure this test guards
            errors.append(e)

    t = threading.Thread(target=drain)
    t.start()
    t.join()
    m.disk.flush()
    assert not errors
    assert len(_files(tmp_path)) == 1
    m.close()


def test_close_preserves_resident_checkpoint_with_busy_handoff(tmp_path):
    """Shutdown must not apply the normal eviction policy's handoff drop."""
    ids = _ids(2000)
    m = _disk_mgr(tmp_path)
    m.begin_request()
    assert m.store_exact_cache(ids, _cache(96))
    m.disk.queue_max_bytes = 1
    m.disk._mark_handoff(-1, 1 << 40)
    m.close()
    fresh = _disk_mgr(tmp_path)
    cache, n = fresh.lookup_exact_cache(ids + [9, 9])
    assert n == 96 and cache is not None
    assert fresh.take_lookup(98, 96).tier == "ssd"
    fresh.close()


def test_close_drains_inflight_write_for_next_manager(tmp_path):
    ids = _ids(3000)
    m = _disk_mgr(tmp_path, persist_on_store=True)
    started, release = threading.Event(), threading.Event()
    real = m.disk._write_payload

    def delayed(*args):
        started.set()
        assert release.wait(5)
        return real(*args)

    m.disk._write_payload = delayed
    m.begin_request()
    assert m.store_exact_cache(ids, _cache(96))
    assert started.wait(5)
    timer = threading.Timer(0.1, release.set)
    timer.start()
    try:
        m.close()
    finally:
        release.set()
        timer.join()
    fresh = _disk_mgr(tmp_path)
    cache, n = fresh.lookup_exact_cache(ids + [9, 9])
    assert n == 96 and cache is not None
    assert fresh.take_lookup(98, 96).tier == "ssd"
    fresh.close()


def test_close_cancels_queued_but_joins_inflight(tmp_path, monkeypatch, caplog):
    from types import SimpleNamespace

    import yunshu_engine.apc_manager as apc_module

    monkeypatch.setattr(apc_module, "DISK_DRAIN_SECONDS", 0.05)
    cancelled = []
    monkeypatch.setattr(
        apc_module._engagement, "count", lambda name: cancelled.append(name)
    )
    m = _disk_mgr(tmp_path, persist_on_store=True)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    real = m.disk._write_payload_impl

    def delayed(*args):
        started.set()
        assert release.wait(5)
        return real(*args)

    m.disk._write_payload_impl = delayed
    m.begin_request()
    assert m.store_exact_cache(_ids(3000), _cache(96))
    assert started.wait(5)
    event = threading.Event()
    with m.disk._in_flight_lock:
        m.disk._in_flight[-123] = event
    with m.disk._pending_lock:
        m.disk._pending_bytes += 1
    m.disk._q.put(("queued", [-123], SimpleNamespace(token_ids=[1, 2, 3]), event, 1))

    def close():
        m.disk.drain_on_close()
        m.disk.close()
        finished.set()

    thread = threading.Thread(target=close)
    thread.start()
    try:
        assert event.wait(2)
        assert not finished.is_set()
        assert cancelled.count("apc_disk_drain_cancelled") == 1
        assert "cancelled queued SSD checkpoint (3 tokens)" in caplog.text
    finally:
        release.set()
        thread.join(5)
    assert finished.is_set()
    fresh = _disk_mgr(tmp_path)
    try:
        cache, n = fresh.lookup_exact_cache(_ids(3000) + [9, 9])
        assert n == 96 and cache is not None
    finally:
        fresh.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["pause", "shutdown"])
async def test_model_lifecycle_persists_resident_checkpoint(tmp_path, operation):
    """Both lifecycle paths await the engine's APC close before a fresh manager opens it."""
    from yunshu_engine.model_manager import ModelEntry, ModelManager, ModelType

    ids = _ids(4000)
    apc = _disk_mgr(tmp_path)
    apc.begin_request()
    assert apc.store_exact_cache(ids, _cache(96))
    apc.disk.queue_max_bytes = 1
    apc.disk._mark_handoff(-1, 1 << 40)

    class Engine:
        def has_active_requests(self):
            return False

        async def stop(self):
            apc.close()

    manager = ModelManager()
    manager._entries["m"] = ModelEntry(
        model_id="m",
        model_path="/x",
        model_type=ModelType.LLM,
        engine=Engine(),
        is_loaded=True,
        estimated_bytes=0,
    )
    if operation == "pause":
        assert (await manager.pause_serving("test"))["unloaded"] == ["m"]
    else:
        await manager.shutdown()
    fresh = _disk_mgr(tmp_path)
    try:
        cache, n = fresh.lookup_exact_cache(ids + [9, 9])
        assert n == 96 and cache is not None
        assert fresh.take_lookup(98, 96).tier == "ssd"
    finally:
        fresh.close()
