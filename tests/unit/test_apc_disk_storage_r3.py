"""SSD-tier findings of the 12-22 storage review (R3-STORAGE): S3, S5, S7. CPU only: plain files, no model."""

from __future__ import annotations

import json
import os
import time
import types

import numpy as np

from yunshu_engine import apc_chunks
from yunshu_engine.apc import cache_gc, disk_budget
from yunshu_engine.apc_restore import RestoreTicket


def _budget(root, cap=0):
    return disk_budget.DiskBudget(
        root, cap_bytes=cap, reserve_pct=0.0, reserve_min_bytes=0
    )


def _file(path, size=64, age=0.0):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.parent.name in ("ns", "live"):
        disk_budget.write_marker(path.parent, None, None)
    path.write_bytes(b"x" * size)
    if age:
        t = time.time() - age
        os.utime(path, (t, t))
    return path


# ── S3: cleanup must not delete a checkpoint that is waiting to be restored ──────────────────────


def _ticket(tmp_path, budget):
    ns = tmp_path / "ns"
    path = _file(ns / "exact_aa.safetensors", age=100)
    chunk = _file(apc_chunks.chunk_path(ns, "c1"), age=100)
    store = types.SimpleNamespace(
        dir=ns,
        budget=budget,
        _unpin_chunks=lambda ids: None,
        _release=lambda p: None,
        _unstage=lambda t: None,
    )
    ticket = RestoreTicket(
        store,
        path,
        {"n": 4, "ids": ["c1"]},
        iter(()),
        {},
        [],
        tokens=(1, 2, 3, 4),
        extra_hash=0,
        min_capacity=None,
    )
    return ticket, path, chunk


def test_the_budget_does_not_evict_a_checkpoint_being_restored(tmp_path):
    budget = _budget(tmp_path, cap=1)
    ticket, path, chunk = _ticket(tmp_path, budget)
    budget.enforce(keep={"ns"})
    assert path.exists() and chunk.exists()
    ticket.close()
    budget.enforce(keep={"ns"})
    assert not path.exists() and not chunk.exists()


def test_a_namespace_with_a_restore_in_it_is_not_pruned_as_stale(tmp_path):
    budget = _budget(tmp_path)
    ticket, path, _ = _ticket(tmp_path, budget)
    assert budget.prune_stale(now=time.time() + 30 * 86400) == []
    assert path.exists()
    ticket.close()


def test_eviction_honours_a_newer_file_time(tmp_path):
    old = _file(tmp_path / "ns" / "exact_aa.safetensors", age=200)
    new = _file(tmp_path / "ns" / "exact_bb.safetensors", age=100)
    budget = _budget(tmp_path, cap=64)
    budget.used()
    budget._last_prune = time.monotonic()  # no full rescan: the listing is the old one
    os.utime(old, None)  # a queued request matched it
    budget.enforce(keep={"ns"})
    assert old.exists() and not new.exists()


def test_a_memory_held_request_keeps_its_checkpoint_recent(tmp_path):
    from yunshu_engine.batch_runner import BatchRunner

    path = _file(tmp_path / "exact_aa.safetensors", age=1000)
    runner = types.SimpleNamespace(
        apc_manager=types.SimpleNamespace(disk_hit_files=lambda ids, salt: [path]),
        driver=types.SimpleNamespace(apc_salt=lambda extra, d, n: (extra, d, n)),
        _driver_extra_hash=lambda job: 0,
        KEEP_RESTORE_S=30.0,
    )
    job = types.SimpleNamespace(ids=[1, 2, 3], ngram=False, priority=0)
    BatchRunner._keep_restore_source(runner, job)
    assert time.time() - path.stat().st_mtime < 5


# ── the real store and real cache classes ──


def _store(tmp_path, monkeypatch):
    from yunshu_engine.apc_manager import SpillDiskStore

    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", 64)
    store = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    store.attach_budget(_budget(tmp_path))
    store.enable_chunks()
    return store


def _cache(n):
    import mlx.core as mx
    from mlx_vlm.models.cache import ArraysCache, KVCache

    rng = np.random.default_rng(0)
    k = rng.standard_normal((1, 2, 400, 8)).astype(np.float32)[:, :, :n]
    kv = KVCache()
    kv.keys = mx.array(k).astype(mx.bfloat16)
    kv.values = mx.array(k + 1).astype(mx.bfloat16)
    kv.offset = n
    ac = ArraysCache(2)
    ac.cache = [mx.arange(n, dtype=mx.int32)[None], mx.ones((1, 2, 2, 2))]
    return [ac, kv]


def _put(store, n):
    from mlx_vlm.apc import _sequence_hash

    tokens = tuple(range(1, n + 1))
    key = _sequence_hash(tokens, 0, 16)
    assert store.write_now(key, tokens, 0, _cache(n), True)
    store.flush()
    return key, tokens


def test_a_superseding_write_does_not_drop_a_checkpoint_being_restored(
    tmp_path, monkeypatch
):
    store = _store(tmp_path, monkeypatch)
    key, tokens = _put(store, 300)
    path = store._shard_path_of(key)
    ticket = store.restore_begin(path, tokens, 0)
    assert store.drop_exact(key) is False and path.exists()
    ticket.close()
    assert store.drop_exact(key) is True and not path.exists()


# ── S5: a damaged chunk is not reused ─────────────────────────────────────────────


def _chunk(tmp_path):
    data = np.arange(96, dtype=np.uint8).reshape(2, 24, 2)
    part = {"k": ("BF16", [2, 24], data)}
    cid = apc_chunks.chunk_id(part)
    path = apc_chunks.chunk_path(tmp_path, cid)
    apc_chunks.write_safetensors(path, part)
    return path, cid


def test_a_whole_chunk_is_usable(tmp_path):
    path, cid = _chunk(tmp_path)
    assert apc_chunks.chunk_usable(path, cid)


def test_a_truncated_or_missing_chunk_is_not_usable(tmp_path):
    path, cid = _chunk(tmp_path)
    assert apc_chunks.chunk_usable(path, cid)
    os.truncate(path, path.stat().st_size - 3)
    assert not apc_chunks.chunk_usable(path, cid)
    path.unlink()
    assert not apc_chunks.chunk_usable(path, cid)


def test_a_chunk_with_changed_bytes_of_the_right_size_is_not_usable(tmp_path):
    path, cid = _chunk(tmp_path)
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0xFF
    path.write_bytes(bytes(raw))
    apc_chunks._VERIFIED.clear()  # a later process: this one trusts what it wrote
    assert not apc_chunks.chunk_usable(path, cid)


def test_the_next_turn_rewrites_a_damaged_chunk_and_restores(tmp_path, monkeypatch):
    import mlx.core as mx

    store = _store(tmp_path, monkeypatch)
    _put(store, 200)
    chunk = sorted(store.dir.glob(f"*{apc_chunks.SUFFIX}"))[0]
    size = chunk.stat().st_size
    os.truncate(chunk, size - 8)  # the next store still remembers it by lineage
    key, _ = _put(store, 300)
    assert chunk.stat().st_size == size
    got = store.load_exact_cache(key)
    assert got is not None
    want = _cache(300)
    assert bool(
        mx.array_equal(got[2][1].keys[..., :300, :], want[1].keys[..., :300, :]).item()
    )
    assert bool(
        mx.array_equal(
            got[2][1].values[..., :300, :], want[1].values[..., :300, :]
        ).item()
    )


def test_a_damaged_chunk_is_rewritten_after_a_restart(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    _put(store, 200)
    chunk = sorted(store.dir.glob(f"*{apc_chunks.SUFFIX}"))[0]
    raw = bytearray(chunk.read_bytes())
    raw[-1] ^= 0xFF  # right size, wrong bytes
    chunk.write_bytes(bytes(raw))
    apc_chunks._VERIFIED.clear()
    again = _store(tmp_path, monkeypatch)  # no lineage in memory
    for n in (300, 320, 340, 360):
        _put(again, n)
    apc_chunks._VERIFIED.clear()
    cid = chunk.name[len(apc_chunks.PREFIX) : -len(apc_chunks.SUFFIX)]
    assert apc_chunks.chunk_usable(chunk, cid)


# ── S7: files that nothing could ever clean ───────────────────────────────────


def _dead_ns(tmp_path, extra=()):
    ns = tmp_path / "0123456789abcdef"
    ns.mkdir()
    (ns / "namespace.json").write_text(
        json.dumps({"model_path": str(tmp_path / "gone"), "signature": None})
    )
    (ns / "span_plans.json").write_text("{}")
    for name in extra:
        _file(ns / name, age=3600)
    return ns


def test_a_dead_namespace_with_span_plans_is_removed(tmp_path):
    ns = _dead_ns(tmp_path, ["span_plans.tmp", "exact_a.safetensors.tmp123"])
    _budget(tmp_path).prune_stale()
    assert not ns.exists()


def test_old_temp_files_are_swept_from_a_live_namespace(tmp_path):
    ns = tmp_path / "live"
    ns.mkdir()
    disk_budget.write_marker(ns, None, None)
    old = [
        _file(ns / n, age=3600)
        for n in (
            "exact_a.safetensors.tmp2998165166",
            "exact_a.5-6.safetensors.tmp7",
            "exact_a.safetensors.25364-54.tmp",
            "chunk_a.apcchunk.1-2.tmp",
            "span_plans.tmp",
        )
    ]
    fresh = _file(ns / "exact_b.safetensors.tmp1")
    kept = _file(ns / "exact_b.safetensors", age=3600)
    foreign = _file(ns / "notes.tmp", age=3600)
    _budget(tmp_path).prune_stale(keep={"live"})
    assert [p for p in old if p.exists()] == []
    assert fresh.exists() and kept.exists() and foreign.exists()


def test_cache_gc_sees_the_temp_names_mlx_writes(tmp_path):
    tmp = _file(tmp_path / "ns" / "exact_a.safetensors.tmp2998165166", age=3600)
    rep = cache_gc.scan(tmp_path)
    assert [f.path for f in rep.findings if f.reason == "tmp-orphan"] == [str(tmp)]


def test_cache_gc_removes_a_dead_namespace_with_no_checkpoint(tmp_path):
    ns = _dead_ns(tmp_path)
    assert cache_gc.scan(tmp_path).stale_namespaces == [ns.name]
    cache_gc.scan(tmp_path, apply=True)
    assert not ns.exists()


def test_the_sweep_and_gc_leave_folders_that_are_not_the_cache_alone(tmp_path):
    root, outside = tmp_path / "cache", tmp_path / "outside"
    model = _file(root / "my-model" / "model.safetensors.tmp1", age=3600)
    (root / "my-model" / "config.json").write_text("{}")
    target = _file(outside / "exact_a.safetensors.tmp1", age=3600)
    (outside / "namespace.json").write_text("{}")
    (root / "link").symlink_to(outside)
    ns = _dead_ns(root)
    (ns / "linked").symlink_to(outside)
    _budget(root).prune_stale(keep={ns.name})
    cache_gc.scan(root, apply=True)
    assert model.exists() and target.exists()


def test_a_chunk_just_written_is_not_read_back(tmp_path, monkeypatch):
    path, cid = _chunk(tmp_path)
    monkeypatch.setattr(apc_chunks, "chunk_id", lambda part: "not read")
    assert apc_chunks.chunk_usable(path, cid)


def test_one_store_after_a_restart_reads_back_one_chunk(tmp_path, monkeypatch):
    store = _store(tmp_path, monkeypatch)
    _put(store, 300)
    apc_chunks._VERIFIED.clear()  # a new process
    again = _store(tmp_path, monkeypatch)
    proofs = []
    real = apc_chunks.chunk_usable

    def usable(path, cid, *a):
        before = len(apc_chunks._VERIFIED)
        ok = real(path, cid, *a)
        proofs.append(len(apc_chunks._VERIFIED) - before)
        return ok

    monkeypatch.setattr(apc_chunks, "chunk_usable", usable)
    _put(again, 330)
    assert len(proofs) >= 4 and sum(proofs) == 1


def test_two_writers_of_the_daily_total_lose_nothing(tmp_path):
    import threading

    def add():
        budget = _budget(tmp_path)
        for _ in range(300):
            budget.count_written(1)

    threads = [threading.Thread(target=add) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert _budget(tmp_path).written_today() == 600
