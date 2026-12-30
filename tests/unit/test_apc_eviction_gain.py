"""SPEC-157 eviction uses the store's bounded gain, with durable exceptions."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import mlx.core as mx
import pytest
from mlx_vlm.apc import _sequence_hash

from tests.support.apc_manager_support import _cache
from tests.support.apc_write_behind_support import _disk_mgr
from yunshu_engine import apc_chunks
from yunshu_engine.apc_manager import SpillDiskStore

GAIN = 64


def _ids(n):
    return tuple(range(2000, 2000 + n))


def _key(ids, extra=0):
    return _sequence_hash(ids, extra, 16)


def _entry(ids, extra=0, cache=None):
    return SimpleNamespace(
        token_ids=ids,
        extra_hash=extra,
        prompt_cache=_cache(len(ids)) if cache is None else cache,
    )


def _put(m, ids, extra=0, cache=None):
    assert m.disk.write_now(
        _key(ids, extra), ids, extra, _entry(ids, extra, cache).prompt_cache, True
    )


def _spill(m, ids, extra=0, cache=None):
    m._spill(_key(ids, extra), _entry(ids, extra, cache))
    m.disk.flush()


def test_small_gain_eviction_keeps_a_bounded_restart_prefix(tmp_path):
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    _put(m, _ids(96))
    _spill(m, _ids(128))
    assert _key(_ids(128)) not in m.disk._exact_index
    assert m.persist_deferred == 1 and m.dropped_lost == 0
    fresh = _disk_mgr(tmp_path)
    got, n = fresh.lookup_exact_cache(_ids(128) + (9, 9))
    assert n == 96 and got is not None and 128 - n < GAIN
    _same(got, _cache(96))
    fresh.close()
    m.close()


@pytest.mark.parametrize("n", (160, 161))
def test_gain_at_or_above_threshold_is_written(tmp_path, n):
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    _put(m, _ids(96))
    _spill(m, _ids(n))
    assert _key(_ids(n)) in m.disk._exact_index
    assert m.persist_deferred == 0
    m.close()


def test_no_disk_prefix_is_never_forgotten_even_below_the_gain(tmp_path):
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    _spill(m, _ids(48))
    assert _key(_ids(48)) in m.disk._exact_index
    assert m.persist_deferred == 0
    m.close()


def test_zero_gain_disables_eviction_deferral(tmp_path):
    m = _disk_mgr(tmp_path, persist_min_gain=0)
    _put(m, _ids(96))
    _spill(m, _ids(128))
    assert _key(_ids(128)) in m.disk._exact_index
    m.close()


@pytest.mark.parametrize("protected", ("_head_keys", "_retention", "_anchors"))
def test_exempt_endpoints_are_written_as_before(tmp_path, protected):
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    _put(m, _ids(96))
    key = _key(_ids(128))
    collection = getattr(m, protected)
    if isinstance(collection, set):
        collection.add(key)
    else:
        collection[key] = (float("inf"), 128) if protected == "_retention" else 128
    _spill(m, _ids(128))
    assert key in m.disk._exact_index and m.persist_deferred == 0
    m.close()


def test_same_head_is_not_proof_of_the_same_conversation_or_salt(tmp_path):
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    _put(m, _ids(96))
    other = (*_ids(32), *range(9000, 9096))
    _spill(m, other)
    _spill(m, _ids(128), extra=7)
    assert _key(other) in m.disk._exact_index
    assert _key(_ids(128), 7) in m.disk._exact_index
    assert m.persist_deferred == 0
    m.close()


@pytest.mark.parametrize("drain", ("maintenance", "close"))
def test_full_drain_writes_ram_only_tips_despite_small_gain(tmp_path, drain):
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    _put(m, _ids(96))
    key = _key(_ids(128))
    m._exact_cache[key] = _entry(_ids(128))
    if drain == "maintenance":
        assert m.shed_ram(1 << 40) > 0
        m.disk.flush()
        assert not m._exact_cache
    else:
        m.close()
    assert key in m.disk._exact_index
    assert m.persist_deferred == 0
    if drain != "close":
        m.close()


def test_active_writer_prefix_counts_after_it_has_left_the_queue(tmp_path, monkeypatch):
    gate, started = threading.Event(), threading.Event()
    real = SpillDiskStore._write_payload_impl

    def held(self, *args):
        started.set()
        assert gate.wait(20)
        return real(self, *args)

    monkeypatch.setattr(SpillDiskStore, "_write_payload_impl", held)
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    try:
        assert m.disk.write_now(_key(_ids(96)), _ids(96), 0, _cache(96))
        assert started.wait(10)
        assert not m.disk.queued_prefix_writes(_ids(128), 0, 0, 127)
        assert not m._write_due(_ids(128), 0)
        assert m._write_due(_ids(128), 7)
        assert m._write_due((*_ids(32), *range(9000, 9096)), 0)
        assert m.persist_deferred == 1
        m._spill(_key(_ids(128)), _entry(_ids(128)))
        assert m.persist_deferred == 2
        assert _key(_ids(128)) not in m.disk._serve[1]
    finally:
        gate.set()
        m.disk.flush()
        m.close()


def _same(got, want):
    def compare(a, b):
        if isinstance(a, mx.array):
            assert isinstance(b, mx.array) and a.dtype == b.dtype and a.shape == b.shape
            assert mx.array_equal(a, b).item()
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b)
            for av, bv in zip(a, b, strict=True):
                compare(av, bv)
        else:
            assert a == b

    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        assert type(a) is type(b)
        compare(a.state, b.state)
        compare(a.meta_state, b.meta_state)


def _family(kind, n):
    from mlx_vlm.models.cache import KVCache, RotatingKVCache
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    if kind == "hybrid":
        return _cache(n)
    cls = {"plain": KVCache, "qsa": QSAKVCache, "rotating": RotatingKVCache}[kind]
    kv = cls(max_size=64, keep=8) if kind == "rotating" else cls()
    rows = mx.arange(n * 8, dtype=mx.float32).reshape(1, 2, n, 4)
    kv.update_and_fetch(rows, -rows - 0.25)
    if kind == "qsa":
        kv.update_indexer(
            mx.arange(n * 4, dtype=mx.float32).reshape(1, n, 4),
            mx.arange(n, dtype=mx.int32)[None, :],
        )
    mx.eval(kv.state)
    return [kv]


@pytest.mark.parametrize("kind", ("plain", "qsa", "hybrid", "rotating"))
def test_real_families_evict_restore_and_branch_from_an_older_turn(
    tmp_path, monkeypatch, kind
):
    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", 64)
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    m.disk.enable_chunks()
    old, current = _ids(256), _ids(288)
    before = _family(kind, 256)
    _spill(m, old, cache=before)
    _spill(m, current, cache=_family(kind, 288))
    assert _key(current) not in m.disk._exact_index
    loaded = m.disk.load_exact_cache(_key(old), prefix_len=256)
    assert loaded is not None
    _same(loaded[2], before)
    # An edited older turn restores the earlier boundary. Its divergent suffix
    # must not mistake the original conversation's later tip for its own prefix.
    branch = (*old, *range(9900, 10028))
    branch_cache = _family(kind, len(branch))
    _spill(m, branch, cache=branch_cache)
    _same(
        m.disk.load_exact_cache(_key(branch), prefix_len=len(branch))[2], branch_cache
    )
    _same(m.disk.load_exact_cache(_key(old), prefix_len=256)[2], before)
    m.close()


def test_sigkill_during_write_keeps_previous_checkpoint_and_sweeps_orphans(
    tmp_path, monkeypatch
):
    import os
    import select
    import signal
    import subprocess
    import sys
    import time

    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", 64)
    proc = subprocess.Popen(
        [sys.executable, "-m", "tests.support.apc_interrupted_write", str(tmp_path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        output = b""
        deadline = time.monotonic() + 30
        while b"MID_WRITE\n" not in output:
            left = deadline - time.monotonic()
            assert left > 0 and select.select([proc.stdout], [], [], left)[0], (
                output.decode()
            )
            chunk = os.read(proc.stdout.fileno(), 65536)
            assert chunk, output.decode()
            output += chunk
        proc.kill()  # this test owns the child; SIGKILL leaves no cleanup handlers
        proc.communicate(timeout=20)
        assert proc.returncode == -signal.SIGKILL
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.communicate(timeout=20)
    fresh = _disk_mgr(tmp_path)
    fresh.disk.enable_chunks()
    assert _key(_ids(448)) not in fresh.disk._exact_index
    old = fresh.disk.load_exact_cache(_key(_ids(256)), prefix_len=256)
    assert old is not None
    _same(old[2], _cache(256))
    # Exactly the three old complete chunks survive, including shared ones.
    assert len(list(fresh.disk.dir.glob("*.apcchunk"))) == 3
    fresh.close()


def test_full_disk_cannot_publish_half_a_checkpoint_or_damage_a_shared_prefix(
    tmp_path, monkeypatch
):
    import errno

    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", 64)
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    m.disk.enable_chunks()
    _put(m, _ids(256))
    real = apc_chunks.write_safetensors
    calls = []

    def full(path, *args, **kwargs):
        calls.append(path)
        if len(calls) == 2:
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(apc_chunks, "write_safetensors", full)
        _spill(m, _ids(448))
    assert len(calls) == 2
    assert _key(_ids(448)) not in m.disk._exact_index
    assert not m.disk._chunks.pending and not m.disk._chunks.writing
    _same(m.disk.load_exact_cache(_key(_ids(256)), prefix_len=256)[2], _cache(256))
    fresh = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    fresh.disk.enable_chunks()
    assert len(list(fresh.disk.dir.glob("*.apcchunk"))) == 3
    assert _key(_ids(448)) not in fresh.disk._exact_index
    # Retrying after space returns repairs/reuses the surviving pieces.
    _spill(fresh, _ids(448))
    _same(fresh.disk.load_exact_cache(_key(_ids(448)), prefix_len=448)[2], _cache(448))
    fresh.close()
    m.close()


@pytest.mark.parametrize(
    ("tps", "gap", "written"),
    # 0.25 s: 40 tokens at 160 tok/s. The bound in tokens (64) stays the ceiling of a fast model.
    ((160.0, 32, False), (160.0, 40, True), (64.0, 16, True), (1e6, 63, False)),
)
def test_what_an_eviction_leaves_unwritten_is_a_wait_not_a_token_count(
    tmp_path, tps, gap, written
):
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    m.disk.prefill_tps = tps
    _put(m, _ids(96))
    _spill(m, _ids(96 + gap))
    assert (_key(_ids(96 + gap)) in m.disk._exact_index) is written
    m.close()


def test_a_store_may_still_wait_for_the_whole_gain(tmp_path):
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN)
    m.disk.prefill_tps = 4.0
    _put(m, _ids(96))
    assert m._write_due(_ids(128), 0) is False
    assert m._eviction_gain() == 1
    m.close()


@pytest.mark.parametrize(
    ("tps", "size", "written"),
    # 32 tokens past the disk copy. At 64 tok/s they are 0.5 s: more than the wait allowed, so only a write that takes
    # longer than that on the MLX thread is put off. At 1e6 tok/s they are nothing.
    (
        (64.0, 0, True),
        (64.0, 400_000_000, True),
        (64.0, 900_000_000, False),
        (1e6, 0, False),
    ),
)
def test_a_checkpoint_ram_cannot_hold_weighs_the_wait_against_the_write(
    tmp_path, monkeypatch, tps, size, written
):
    m = _disk_mgr(tmp_path, persist_min_gain=GAIN, persist_on_store=True)
    m.memory_max_bytes = 1
    m._tier_unreliable = lambda size: False
    m.disk.prefill_tps = tps
    _put(m, _ids(96))
    monkeypatch.setattr(m.disk, "estimate_append_bytes", lambda *a: size)
    m.begin_request()
    assert m.store_exact_cache(_ids(128), _cache(128)) is written
    m.disk.flush()
    assert (_key(_ids(128)) in m.disk._exact_index) is written
    m.close()
