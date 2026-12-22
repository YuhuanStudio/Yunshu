"""An SSD restore is admitted at its real cost (production 12-11: every 660-690K-token Qwen4 turn re-prefilled cold).

Upstream asks ``_make_room`` for twice the checkpoint's bytes before loading it and for twice its capacity footprint
after (load + reserve copy, all entries at once). The reserve copy runs one entry at a time here, so the restore needs
the bytes once plus an entry, and after the load only the growth past what is resident (``apc_manager._DISK_RESTORE``)."""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _mgr  # noqa: E402
from yunshu_engine.apc_manager import SpillDiskStore  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


TOKENS = list(range(100, 612))


def _on_disk_only(tmp_path, headroom_times):
    """A checkpoint written to the SSD tier and gone from RAM; free memory for ``headroom_times`` checkpoints."""
    from mlx_vlm.apc import _cache_nbytes, _sequence_hash

    m = _mgr()
    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    m.disk = disk
    cache = _cache(len(TOKENS))
    nbytes = _cache_nbytes(cache)
    key = _sequence_hash(tuple(TOKENS), 0, m.block_size)
    assert disk.write_now(key, tuple(TOKENS), 0, cache, True)
    disk.flush()
    m.memory_reserve_bytes = 0
    m._prefill_reserve_bytes = 0
    m._memory_headroom = lambda: int(headroom_times * nbytes)
    return m


def test_an_ssd_restore_with_room_for_its_bytes_once_is_served(tmp_path):
    m = _on_disk_only(
        tmp_path, 1.5
    )  # upstream wanted 2x: skipped, and the prompt prefilled cold
    cache, n = m.lookup_exact_cache(TOKENS + [5, 6], extra_hash=0)
    assert n == len(TOKENS) and cache is not None
    assert m.stats.memory_skips == 0


def test_an_ssd_restore_with_no_room_is_still_refused(tmp_path):
    m = _on_disk_only(tmp_path, 0.5)
    cache, n = m.lookup_exact_cache(TOKENS + [5, 6], extra_hash=0)
    assert (cache, n) == (None, 0) and m.stats.memory_skips == 1


def test_the_restored_cache_is_the_stored_one_with_capacity(tmp_path):
    m = _on_disk_only(tmp_path, 10)
    cache, n = m.lookup_exact_cache(TOKENS + [5, 6], extra_hash=0)
    assert n == len(TOKENS)
    kv = cache[1]
    assert kv.offset == len(TOKENS) and kv.keys.shape[2] >= len(TOKENS)
    original = _cache(len(TOKENS))[1]
    assert mx.array_equal(kv.keys[..., : len(TOKENS), :], original.keys)
    assert mx.array_equal(kv.values[..., : len(TOKENS), :], original.values)


def test_an_owned_checkpoint_over_the_ram_budget_goes_to_the_writer(
    tmp_path, monkeypatch
):
    """A reference checkpoint too large for RAM is no longer serialized on the calling (MLX) thread."""
    import threading

    from mlx_vlm.apc import _sequence_hash

    import yunshu_engine.apc_manager as am

    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    threads = []
    real = SpillDiskStore._write_exact_cache_snapshot

    def spy(self, path, snapshot):
        threads.append(threading.current_thread().name)
        return real(self, path, snapshot)

    monkeypatch.setattr(SpillDiskStore, "_write_exact_cache_snapshot", spy)
    key = _sequence_hash(tuple(TOKENS), 0, 16)
    token = am._OWNED_SNAPSHOT.set(True)
    try:
        assert disk.save_exact_cache(
            key, tuple(TOKENS), 0, _cache(len(TOKENS)), synchronous=True
        )
    finally:
        am._OWNED_SNAPSHOT.reset(token)
    disk.flush()
    assert (
        threads and threads[0] != threading.current_thread().name
    )  # written by the writer thread
    assert disk.handoff_outstanding_bytes() == 0
    assert key in disk._exact_index


def test_an_owned_checkpoint_already_on_disk_leaves_no_outstanding_bytes(tmp_path):
    """Storing the same checkpoint again is deduplicated by the writer without a finish callback: no mark may stay."""
    from mlx_vlm.apc import _sequence_hash

    import yunshu_engine.apc_manager as am

    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    key = _sequence_hash(tuple(TOKENS), 0, 16)
    token = am._OWNED_SNAPSHOT.set(True)
    try:
        for _ in range(3):
            assert disk.save_exact_cache(
                key, tuple(TOKENS), 0, _cache(len(TOKENS)), synchronous=True
            )
            disk.flush()
    finally:
        am._OWNED_SNAPSHOT.reset(token)
    assert disk.handoff_outstanding_bytes() == 0


def test_an_eviction_handoff_of_a_checkpoint_already_on_disk_leaves_no_outstanding_bytes(
    tmp_path,
):
    """RAM evicts a checkpoint that was written at store time: the writer deduplicates it without a finish callback."""
    from mlx_vlm.apc import _cache_nbytes, _sequence_hash

    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    key = _sequence_hash(tuple(TOKENS), 0, 16)
    cache = _cache(len(TOKENS))
    assert disk.write_now(key, tuple(TOKENS), 0, cache, True)  # on disk already
    disk._mark_handoff(  # what the eviction handoff does (bytes + the checkpoint's token length)
        key, int(_cache_nbytes(cache)), len(TOKENS)
    )
    assert disk.write_now(key, tuple(TOKENS), 0, cache, False)
    disk.flush()
    assert disk.handoff_outstanding_bytes() == 0


def test_a_long_lookup_serves_a_pending_handoff_from_the_in_flight_payload(
    tmp_path, monkeypatch
):
    """The next turn arrives while its checkpoint is still being written: the lookup serves that
    file's payload from the writer's memory instead of waiting for it (DEFECT-4 + scope note 2,
    lead 02:45: the 15 s bound abandoned a 23.8 GiB write 2.1 s from landing and the 955K turn
    re-prefilled cold — serving is immediate and the write finishes behind the hit). The 12-12
    incident class (a lookup going cold on a pending checkpoint) stays covered: the served
    boundary is the checkpoint's full length, and the mark clears once the writer finishes."""
    import time as _time

    from mlx_vlm.apc import _cache_nbytes, _sequence_hash

    import yunshu_engine.apc_manager as am

    monkeypatch.setattr(am, "HANDOFF_WAIT_MIN_TOKENS", 1)
    real = SpillDiskStore._write_payload_impl

    def slow(self, *a, **k):
        _time.sleep(0.5)
        return real(self, *a, **k)

    monkeypatch.setattr(SpillDiskStore, "_write_payload_impl", slow)
    m = _mgr()
    disk = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    m.disk = disk
    cache = _cache(len(TOKENS))
    key = _sequence_hash(tuple(TOKENS), 0, m.block_size)
    disk._mark_handoff(key, int(_cache_nbytes(cache)), len(TOKENS))
    assert disk.write_now(
        key, tuple(TOKENS), 0, cache, False
    )  # queued: the writer is still on it
    m.memory_reserve_bytes = 0
    m._prefill_reserve_bytes = 0
    _, n = m.lookup_exact_cache(TOKENS + [5, 6], extra_hash=0)
    assert n == len(TOKENS)
    # the write finishes behind the hit: the flush joins the writer and the mark clears
    disk.flush()
    assert disk.handoff_outstanding_bytes() == 0


def test_a_large_prefill_reserve_does_not_refuse_an_ssd_restore(tmp_path, monkeypatch):
    """Production 12-12 06:03: a 360K-token restore had loaded and needed 1.1 GiB more, but upstream's required counted the
    whole prompt's prefill reserve (30 GiB, which the batch runner's admission already holds) and the turn prefilled cold."""
    m = _on_disk_only(tmp_path, 1.5)
    huge = 10 * m._memory_headroom()
    monkeypatch.setattr(m.memory_plan, "observe_cache", lambda *a, **k: huge)
    m._prefill_reserve_bytes = huge
    cache, n = m.lookup_exact_cache(TOKENS + [5, 6], extra_hash=0)
    assert n == len(TOKENS) and cache is not None
    assert m.stats.memory_skips == 0


def test_an_ssd_restore_reserve_leaves_out_the_prompt_inputs(tmp_path):
    """Production 12-12 10:15: a 906K-token restore needed 2.8 GiB with 18.7 free and was refused for a 16.5 GiB reserve
    that counted the input embeddings of every prompt token, which the restore does not prefill."""
    m = _on_disk_only(tmp_path, 1.5)
    huge = 10 * m._memory_headroom()
    calls = []

    def policy(ctx, storing, uncached_tokens=None):
        calls.append(uncached_tokens)
        return huge if uncached_tokens is None else 0

    m.reserve_policy = policy
    m.reserve_context = len(TOKENS) + 2
    cache, n = m.lookup_exact_cache(TOKENS + [5, 6], extra_hash=0)
    assert n == len(TOKENS) and cache is not None
    assert m.stats.memory_skips == 0
    assert 0 in calls
    # outside a restore the whole prompt's reserve still applies
    assert m.memory_reserve_bytes == huge


def test_admission_reserve_drops_the_inputs_only_when_asked():
    from yunshu_engine.memory_admission import MemoryGate

    gate = MemoryGate.__new__(MemoryGate)
    gate.workspace = (1 << 20, 100)
    gate.workspace_bound = None
    gate.act_per_token = 24 * 1000
    full = gate.apc_reserve_bytes(1000, storing=False)
    tail = gate.apc_reserve_bytes(1000, storing=False, uncached_tokens=0)
    assert full - tail == 1000 * 1000
