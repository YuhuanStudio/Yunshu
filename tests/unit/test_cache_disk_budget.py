"""One disk budget per SSD-cache root: a global cap across namespaces, stale-namespace
pruning, a free-space reserve, and write errors (ENOSPC) that drop the checkpoint, warn once
and pause instead of crashing or leaving temp files. APC tier."""

from __future__ import annotations

import errno
import logging
import os
import time
from collections import namedtuple
from pathlib import Path

import mlx.core as mx
import pytest

from yunshu_engine.apc import cache_gc, disk_budget
from yunshu_engine.apc.disk_budget import GIB, DiskBudget

BLOCK = 16
Usage = namedtuple("Usage", "total used free")


def _budget(root, cap=0, **kw):
    kw.setdefault("reserve_pct", 0.0)
    kw.setdefault("reserve_min_bytes", 0)
    kw.setdefault("recheck_s", 0.0)
    return DiskBudget(root, cap_bytes=cap, **kw)


def _free(monkeypatch, free_gib, total_gib=1000):
    monkeypatch.setattr(
        disk_budget,
        "disk_usage",
        lambda p: Usage(total_gib * GIB, (total_gib - free_gib) * GIB, free_gib * GIB),
    )


def _cache(n=32):
    from mlx_vlm.models.cache import KVCache

    kv = KVCache()
    kv.keys = mx.ones((1, 2, n, 4), dtype=mx.bfloat16)
    kv.values = mx.ones((1, 2, n, 4), dtype=mx.bfloat16) * 2
    kv.offset = n
    return [kv]


def _apc_store(root, ns, budget):
    from yunshu_engine.apc_manager import SpillDiskStore

    store = SpillDiskStore(root, namespace=ns, num_workers=1)
    store.attach_budget(budget)
    return store


def _apc_put(store, seed):
    from mlx_vlm.apc import _sequence_hash

    tokens = tuple(range(seed * 100, seed * 100 + 32))
    key = _sequence_hash(tokens, 0, BLOCK)
    ok = store.write_now(key, tokens, 0, _cache(), True)
    store.flush()
    return key, ok


def _files(root):
    return [p for p in Path(root).rglob("*.safetensors")]


def _leftovers(root):
    return [
        p for p in Path(root).rglob("*") if p.is_file() and disk_budget.is_tmp(p.name)
    ]


def _age(path, days):
    t = time.time() - days * 86400
    os.utime(path, (t, t))


# ── global cap across namespaces ───────────────────────────────────────────────
def test_apc_global_cap_evicts_lru_across_namespaces(tmp_path, monkeypatch):
    _free(monkeypatch, 900)
    probe = _budget(tmp_path)
    s0 = _apc_store(tmp_path, "probe", probe)
    k, _ = _apc_put(s0, 9)
    one = s0._exact_index[k].stat().st_size
    s0.close()
    for p in (tmp_path / "probe").iterdir():
        p.unlink()
    (tmp_path / "probe").rmdir()

    cap = int(one * 4.5)
    budget = _budget(tmp_path, cap=cap)
    stores = [_apc_store(tmp_path, f"ns{i}", budget) for i in range(3)]
    keys = []
    for round_ in range(3):
        for i, st in enumerate(stores):
            keys.append(_apc_put(st, round_ * 3 + i + 1)[0])
    total = sum(p.stat().st_size for p in _files(tmp_path))
    assert total <= cap, f"{total} > global cap {cap}"
    assert len(_files(tmp_path)) == 4
    # the survivors are the most recent writes, not "the first namespace's"
    present = {p.stem for p in _files(tmp_path)}
    newest = {stores[0]._exact_id_for(k) for k in keys[-4:]}
    assert present == newest
    for st in stores:
        st.close()


def test_apc_cap_is_min_of_cap_and_free_space(tmp_path, monkeypatch):
    _free(monkeypatch, 30)  # 30 GiB free, 10 GiB reserve
    b = _budget(tmp_path, cap=64 * GIB, reserve_min_bytes=10 * GIB)
    assert b.effective_cap() == 20 * GIB  # used 0 + free 30 - reserve 10
    _free(monkeypatch, 12)  # space shrinks later: re-checked, not fixed at startup
    assert b.effective_cap() == 2 * GIB


# ── stale namespaces ───────────────────────────────────────────────────────────
def test_stale_namespace_is_pruned_fresh_and_own_are_kept(tmp_path, monkeypatch):
    _free(monkeypatch, 900)
    budget = _budget(tmp_path, stale_days=7)
    old = _apc_store(tmp_path, "old", budget)
    _apc_put(old, 1)
    old.close()
    new = _apc_store(tmp_path, "new", budget)
    _apc_put(new, 2)
    for p in (tmp_path / "old").rglob("*"):
        if p.is_file():
            _age(p, 10)
    _age(tmp_path / "old", 10)
    removed = budget.prune_stale()
    assert [r[0] for r in removed] == ["old"]
    assert not (tmp_path / "old").exists()
    assert len(_files(tmp_path / "new")) == 1
    new.close()


def test_namespace_whose_checkpoint_is_gone_is_pruned(tmp_path, monkeypatch):
    _free(monkeypatch, 900)
    ns = tmp_path / "dead"
    ns.mkdir()
    (
        ns / "exact_" + "0" * 0
        if False
        else ns / ("exact_" + "a" * 32 + ".safetensors")
    ).write_bytes(b"x" * 10)
    disk_budget.write_marker(ns, str(tmp_path / "no-such-model"), "abc")
    live = tmp_path / "model"
    live.mkdir()
    (live / "config.json").write_text("{}")
    from yunshu_engine.apc.fingerprint import checkpoint_fingerprint

    keep = tmp_path / "keep"
    keep.mkdir()
    (keep / ("exact_" + "b" * 32 + ".safetensors")).write_bytes(b"x" * 10)
    disk_budget.write_marker(
        keep, str(live), checkpoint_fingerprint(live, digest_size=8)
    )
    assert disk_budget.namespace_orphaned(ns) == "checkpoint gone"
    assert disk_budget.namespace_orphaned(keep) is None
    (live / "config.json").write_text('{"x": 1}')  # revised in place
    assert disk_budget.namespace_orphaned(keep) == "checkpoint changed"
    removed = _budget(tmp_path, stale_days=0).prune_stale()
    assert {r[0] for r in removed} == {"dead", "keep"}


def test_gc_reports_and_removes_stale_namespaces(tmp_path):
    ns = tmp_path / "oldns"
    disk_budget.write_marker(ns, None, None)
    f = ns / ("shard_" + "c" * 32 + ".safetensors")
    # a valid empty safetensors file: header "{}"
    f.write_bytes((2).to_bytes(8, "little") + b"{}")
    _age(f, 30)
    _age(ns, 30)
    rep = cache_gc.scan(tmp_path, stale_days=7)
    assert rep.stale_namespaces == ["oldns"]
    assert rep.by_reason() == {"stale-namespace": 1}
    assert f.exists()  # dry run
    cache_gc.scan(tmp_path, stale_days=7, apply=True)
    assert not ns.exists()


# ── free-space reserve ─────────────────────────────────────────────────────────
def test_reserve_blocks_writes_then_resumes(tmp_path, monkeypatch):
    budget = _budget(tmp_path, reserve_pct=10, reserve_min_bytes=20 * GIB)
    store = _apc_store(tmp_path, "ns", budget)
    _free(monkeypatch, 15)  # < max(10% of 1000 GiB = 100, 20)
    key, ok = _apc_put(store, 1)
    assert not ok and not _files(tmp_path) and not _leftovers(tmp_path)
    assert budget.dropped_writes == 1
    _free(monkeypatch, 500)
    key, ok = _apc_put(store, 1)
    assert ok and len(_files(tmp_path)) == 1
    store.close()


def test_reserve_is_max_of_percent_and_floor(tmp_path, monkeypatch):
    _free(monkeypatch, 500, total_gib=1000)
    assert disk_budget.reserve_bytes(tmp_path, 10, 20 * GIB) == 100 * GIB
    _free(monkeypatch, 50, total_gib=100)
    assert disk_budget.reserve_bytes(tmp_path, 10, 20 * GIB) == 20 * GIB


# ── write errors ───────────────────────────────────────────────────────────────
def _enospc(monkeypatch):
    real = mx.save_safetensors
    state = {"fail": True}

    def save(path, *a, **k):
        if state["fail"]:
            Path(path).write_bytes(b"partial")  # what a full disk leaves behind
            raise OSError(errno.ENOSPC, "No space left on device")
        return real(path, *a, **k)

    monkeypatch.setattr(mx, "save_safetensors", save)
    return state


def test_apc_enospc_drops_checkpoint_warns_once_cleans_and_resumes(
    tmp_path, monkeypatch, caplog
):
    _free(monkeypatch, 900)
    budget = _budget(tmp_path)
    store = _apc_store(tmp_path, "ns", budget)
    state = _enospc(monkeypatch)
    with caplog.at_level(logging.WARNING):
        for i in range(1, 4):
            _, ok = _apc_put(store, i)
            assert ok is False
    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]
    assert all(r.exc_info is None for r in warnings)
    assert "No space left" in warnings[0].getMessage()
    assert not _files(tmp_path) and not _leftovers(tmp_path)
    assert budget.paused
    state["fail"] = False  # space is back
    key, ok = _apc_put(store, 4)
    assert ok and not budget.paused
    assert store.load_exact_cache(key, prefix_len=32) is not None
    store.close()


def test_paused_budget_skips_writes_until_recheck(tmp_path, monkeypatch):
    _free(monkeypatch, 900)
    budget = _budget(tmp_path, recheck_s=3600)
    budget.record_failure(OSError(errno.ENOSPC, "No space left on device"))
    assert budget.allow_write(1) is False
    budget._paused_at -= 7200
    assert budget.allow_write(1) is True


def test_nothing_is_evicted_while_writes_are_paused_after_an_error(
    tmp_path, monkeypatch
):
    ns = _full_of_checkpoints(tmp_path, 3, 1)
    _volume(monkeypatch, tmp_path, 20 * GIB)
    budget = _budget(tmp_path, reserve_min_bytes=20 * GIB, recheck_s=3600)
    budget.record_failure(OSError(errno.ENOSPC, "No space left on device"))
    assert budget.allow_write(CHUNK) is False
    assert len(_files(ns)) == 3


def test_apc_other_write_error_does_not_raise(tmp_path, monkeypatch):
    _free(monkeypatch, 900)
    budget = _budget(tmp_path)
    store = _apc_store(tmp_path, "ns", budget)

    def boom(*a, **k):
        raise OSError(errno.EIO, "Input/output error")

    monkeypatch.setattr(mx, "save_safetensors", boom)
    _, ok = _apc_put(store, 1)
    assert ok is False and not _leftovers(tmp_path)
    store.close()


@pytest.mark.parametrize("n", [0])
def test_budget_status_lists_namespaces(tmp_path, n):
    for ns in ("nsa", "nsb"):
        disk_budget.write_marker(tmp_path / ns, None, None)
        (tmp_path / ns / ("exact_" + "d" * 32 + ".safetensors")).write_bytes(b"x" * 100)
    st = _budget(tmp_path).status()
    assert st.namespaces == {"nsa": 100, "nsb": 100} and st.used == 200


def test_a_store_that_is_gone_is_not_kept_alive_by_the_budget_and_its_files_are_removed(
    tmp_path,
):
    """The budget is a per-root singleton: a strong owner callback pinned the unloaded model's cache store (and the model)."""
    import gc
    import weakref

    class Store:
        def evict(self, path):
            path.unlink()
            return True

        def busy(self):
            return set()

    budget = DiskBudget(tmp_path, cap_bytes=1, reserve_pct=0, reserve_min_bytes=0)
    store = Store()
    ref = weakref.ref(store)
    budget.register_owner("ns", store.evict, store.busy)
    del store
    gc.collect()
    assert ref() is None
    leftover = tmp_path / "ns" / "x.safetensors"
    disk_budget.write_marker(leftover.parent, None, None)
    leftover.write_bytes(b"0" * 64)
    entry = next((e for e in budget._scan(force=True) if e.path == leftover), None)
    assert entry is not None and budget._drop(entry) is True and not leftover.exists()


@pytest.mark.parametrize("above_reserve", [-0.1, 0.5])
def test_the_caches_own_files_make_room_for_the_new_one(
    tmp_path, monkeypatch, above_reserve
):
    """Other software filled the volume: the cache evicts its own files and the new checkpoint is written (R2-MEMORY M11,
    review F4). ``above_reserve``: free space over the reserve before the write, in file sizes: under it, or over it by
    less than the new file."""
    reserve = 20 * GIB
    budget = _budget(tmp_path, reserve_pct=0, reserve_min_bytes=reserve)
    store = _apc_store(tmp_path, "ns", budget)
    _free(monkeypatch, 500)
    assert _apc_put(store, 1)[1] and _apc_put(store, 2)[1]
    had = sum(f.stat().st_size for f in _files(tmp_path))
    one = had // 2
    base = (
        reserve + had + int(above_reserve * one)
    )  # free = base - what the cache holds

    def usage(_p):
        return Usage(10**15, 0, base - sum(f.stat().st_size for f in _files(tmp_path)))

    monkeypatch.setattr(disk_budget, "disk_usage", usage)
    assert _apc_put(store, 3)[1], "the new checkpoint must be written"
    assert usage(None).free >= reserve
    store.close()


def test_a_write_that_can_never_fit_keeps_the_files_above_the_reserve(
    tmp_path, monkeypatch
):
    """R2 second review S2: free 2 files over the reserve, 1 cached, a write of 20: nothing is deleted."""
    reserve = 20 * GIB
    budget = _budget(tmp_path, reserve_pct=0, reserve_min_bytes=reserve)
    store = _apc_store(tmp_path, "ns", budget)
    _free(monkeypatch, 500)
    assert _apc_put(store, 1)[1]
    one = _files(tmp_path)[0].stat().st_size
    base = reserve + 3 * one

    def usage(_p):
        return Usage(10**15, 0, base - sum(f.stat().st_size for f in _files(tmp_path)))

    monkeypatch.setattr(disk_budget, "disk_usage", usage)
    assert not budget.allow_write(20 * one)
    assert len(_files(tmp_path)) == 1
    store.close()


def _volume(monkeypatch, root, free_when_full, extra=lambda: 0):
    """A simulated volume: free space shrinks by what lies under ``root`` and grows back when it is deleted."""
    base = free_when_full + sum(f.stat().st_size for f in _files(root))
    monkeypatch.setattr(
        disk_budget,
        "disk_usage",
        lambda p: Usage(
            10**15, 0, base - sum(f.stat().st_size for f in _files(root)) + extra()
        ),
    )


CHUNK = 4096


def _chunk(budget, ns, name):
    """One chunk of a checkpoint, written the way the stores do: ask, write, note."""
    if not budget.allow_write(CHUNK):
        return False
    path = ns / f"{name}.safetensors"
    path.write_bytes(b"c" * CHUNK)
    budget.note_written(path)
    return True


def _full_of_checkpoints(tmp_path, count, chunks):
    ns = tmp_path / "ns"
    disk_budget.write_marker(ns, None, None)
    for i in range(count):
        for j in range(chunks):
            p = ns / f"old{i}_{j}.safetensors"
            p.write_bytes(b"o" * CHUNK)
            _age(p, (count - i) / 24)
    return ns


def test_a_longer_checkpoint_than_the_evicted_one_is_written_chunk_by_chunk(
    tmp_path, monkeypatch
):
    """Old checkpoints of 4 chunks, new ones of 6, the volume at the reserve: a 30 s cooldown measured against the
    free space before the eviction refused the fifth chunk and threw the written ones away."""
    ns = _full_of_checkpoints(tmp_path, 10, 4)
    reserve = 20 * GIB
    _volume(monkeypatch, tmp_path, reserve)
    budget = _budget(tmp_path, reserve_min_bytes=reserve, recheck_s=3600)
    for turn in range(3):
        written = [_chunk(budget, ns, f"new{turn}_{j}") for j in range(6)]
        assert all(written), (turn, written)


@pytest.mark.parametrize("leak", [0, 1])
def test_space_that_does_not_show_up_costs_one_eviction_only(
    tmp_path, monkeypatch, leak
):
    """Deleted space held by snapshots (free stays), also while another program frees ``leak`` bytes per look."""
    ns = _full_of_checkpoints(tmp_path, 10, 1)
    looks = [0]

    def usage(_p):
        looks[0] += leak
        return Usage(10**15, 0, 20 * GIB - CHUNK + looks[0])

    monkeypatch.setattr(disk_budget, "disk_usage", usage)
    budget = _budget(tmp_path, reserve_min_bytes=20 * GIB, recheck_s=0.0)
    for i in range(12):
        _chunk(budget, ns, f"new{i}")
    assert len(_files(tmp_path)) == 8


# ── the cache directory is user-chosen: only our marked folders are touched ────
def test_a_full_volume_never_takes_files_that_are_not_the_caches(tmp_path, monkeypatch):
    """A model kept under the cache root was deleted by the eviction for the reserve: every *.safetensors below the
    root counted as cache. Only folders with our marker are listed, and nothing is reached through a link."""
    root = tmp_path / "cache"
    outside = tmp_path / "outside"
    mine = [
        root / "my-model" / "model.safetensors",  # a foreign folder
        root / "loose.safetensors",  # a foreign file
        root
        / "shards"
        / "model-00001.safetensors",  # a folder a sweep could take whole
        outside / "linked.safetensors",
    ]
    for p in mine:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"w" * 4096)
        _age(p, 30)
        _age(p.parent, 30)
    disk_budget.write_marker(outside, None, None)
    (root / "link").symlink_to(outside, target_is_directory=True)
    ours = root / "ns"
    disk_budget.write_marker(ours, None, None)
    (ours / "shard_a.safetensors").write_bytes(b"c" * 4096)
    (ours / "in").symlink_to(outside, target_is_directory=True)

    _free(monkeypatch, 0)  # under the reserve: everything of the cache's own must go
    budget = _budget(root, cap=1, stale_days=7, reserve_min_bytes=GIB)
    assert [e.path for e in disk_budget.scan_root(root)] == [
        ours / "shard_a.safetensors"
    ]
    budget.enforce()
    budget.prune_stale(now=time.time() + 90 * 86400)
    cache_gc.scan(root, max_bytes=1, apply=True, stale_days=7)
    assert [p for p in mine if not p.exists()] == []
    assert not (ours / "shard_a.safetensors").exists()


def test_an_attached_store_marks_its_namespace(tmp_path):
    store = _apc_store(tmp_path, "ns", _budget(tmp_path))
    assert disk_budget.is_namespace(tmp_path / "ns")
    store.close()
