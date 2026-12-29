"""B-203: remove a row's past publications, not just its final checkpoint."""

from __future__ import annotations

import threading
from collections import OrderedDict
from pathlib import Path

import pytest

from tests.support.apc_write_behind_support import _cache, _disk_mgr
from tests.support.round_driver_generic_support import TinyLM, make, mx, prompt, request
from yunshu_engine.apc_manager import SpillDiskStore, _sequence_hash


def _run(driver):
    events = []
    while driver.busy():
        events.extend(driver.step())
    return events


def test_three_chunk_poison_is_removed_before_retry_and_restart(tmp_path):
    class PoisonLM(TinyLM):
        poison = True
        poisoned_at = []

        def __call__(self, inputs, *, cache, **kw):
            offset = int(mx.array(cache[0].offset).reshape(-1)[0])
            out = super().__call__(inputs, cache=cache, **kw)
            if self.poison and inputs.shape[1] > 1 and offset >= 8:
                self.poisoned_at.append(offset)
                cache[0].keys[..., int(cache[0].offset) - 1, :] = float("nan")
                cache[0].values[..., int(cache[0].offset) - 1, :] = float("nan")
                out.logits[..., 0] = float("nan")
            return out

    lm = PoisonLM()
    ids = prompt(24)
    plan = {"points": [(8, 300), (16, 300)], "lookup_points": [16, 8]}

    def manager():
        m = _disk_mgr(tmp_path, persist_on_store=True, persist_min_gain=0)
        m._memory_headroom = lambda: 64 << 30
        m.block_size = 4
        m.exact_cache_min_tokens = 1
        return m

    m = manager()
    driver = make(lm, chunk=8, apc=m)
    driver.idle_budget = 8
    # An unrelated conversation retains its checkpoint and completes beside the fault.
    good_ids = [3, 4, 5, 6, 7, 8, 9, 10]
    driver.add(
        request(
            lm,
            good_ids,
            8,
            handle="good",
            cache_plan={"points": [(4, 300)], "lookup_points": [4]},
        )
    )
    driver.add(request(lm, ids, 5, handle="bad", cache_plan=plan))
    events = []
    stored_lengths = set()
    try:
        while driver.busy():
            events.extend(driver.step())
            # A subsequent admission or explicit flush may publish captures before
            # the last prompt chunk has any logits. This is the reported failure.
            driver.flush_checkpoints()
            stored_lengths.update(
                len(e.token_ids)
                for e in m._exact_cache.values()
                if tuple(e.token_ids) == tuple(ids[: len(e.token_ids)])
            )
        assert {8, 16} <= stored_lengths
        assert {8, 16} <= set(lm.poisoned_at)
        assert len([e for e in events if e.handle == "good"]) == 8
        assert all(e.fault is None for e in events if e.handle == "good")
        assert len([e for e in events if e.handle == "bad" and e.fault]) == 1
        m.disk.flush()
        assert all(
            tuple(e.token_ids) != tuple(ids[: len(e.token_ids)])
            for e in m._exact_cache.values()
        )
        assert (
            m.disk.find_exact_prefix(
                ids + [1],
                extra_hash=driver.apc_salt(0, False, False),
                block_size=m.block_size,
            )
            is None
        )
        good_keys = set(m._exact_cache)
        assert good_keys
        lm.poison = False
        driver.add(request(lm, ids, 5, handle="retry", cache_plan=plan))
        retry = _run(driver)
        cold = make(lm, chunk=8)
        cold.idle_budget = 8
        cold.add(request(lm, ids, 5, cache_plan=plan))
        expected = _run(cold)
        assert all(e.fault is None for e in retry)
        assert [e.token for e in retry] == [e.token for e in expected]
        assert good_keys <= set(m._exact_cache)
    finally:
        m.close()
    restarted = manager()
    try:
        again = make(lm, chunk=8, apc=restarted)
        again.idle_budget = 8
        again.add(request(lm, ids, 5, cache_plan=plan))
        got = _run(again)
        assert all(e.fault is None for e in got)
        assert [e.token for e in got] == [e.token for e in expected]
    finally:
        restarted.close()


@pytest.mark.parametrize("tier", ["ram", "ssd"])
def test_restored_poison_source_is_dropped_even_when_longer_than_hit(tmp_path, tier):
    from mlx_vlm.models.cache import KVCache

    lm = TinyLM()
    ids = prompt(32)
    m = _disk_mgr(tmp_path, persist_on_store=True, persist_min_gain=0)
    m._memory_headroom = lambda: 64 << 30
    m.block_size = 4
    m.exact_cache_min_tokens = 1
    driver = make(lm, chunk=8, apc=m)
    driver.idle_budget = 8
    salt = driver.apc_salt(0, False, False)
    caches = [KVCache() for _ in lm.layers]
    lm(mx.array([ids[:24]]), cache=caches)
    caches[0].keys[..., 0, :] = float("nan")
    caches[0].values[..., 0, :] = float("nan")
    # Dense K/V can restore a prefix shorter than the source entry.
    m.begin_request()
    assert m.store_exact_cache(ids[:24], caches, extra_hash=salt)
    key = _sequence_hash(ids[:24], salt, m.block_size)
    # This dense checkpoint carries the same split plan at the requested cut.
    m._span_plans[_sequence_hash(ids[:16], salt, m.block_size)] = ()
    m.disk.flush()
    if tier == "ssd":
        m.clear_tier("ram")
        m._span_plans[_sequence_hash(ids[:16], salt, m.block_size)] = ()
    try:
        restored = driver.add(
            request(
                lm, ids, 3, cache_plan={"points": [(16, 300)], "lookup_points": [16]}
            )
        )
        assert restored == 16, (
            [
                (len(e.token_ids), e.extra_hash, type(e.prompt_cache[0]).__name__)
                for e in m._exact_cache.values()
            ],
            salt,
            list(m.lookups),
        )
        events = _run(driver)
        assert any(e.fault for e in events)
        m.disk.flush()
        assert key not in m._exact_cache and key not in m.disk._exact_index
        assert not m.disk.serveable_prefix_write(ids, salt, 0)
        assert driver.add(request(lm, ids, 3, handle="healthy")) == 0
        assert all(e.fault is None for e in _run(driver))
    finally:
        m.close()


def test_quarantine_cancels_queued_write_and_rejects_active_write(
    tmp_path, monkeypatch
):
    m = _disk_mgr(tmp_path, persist_on_store=True, persist_min_gain=0)
    m._memory_headroom = lambda: 64 << 30
    disk = m.disk
    started, gate = threading.Event(), threading.Event()
    original = disk._write_payload_impl

    def held(*args):
        started.set()
        assert gate.wait(20)
        return original(*args)

    monkeypatch.setattr(disk, "_write_payload_impl", held)
    tokens = [list(range(base, base + 96)) for base in (1000, 2000, 3000)]
    keys = [_sequence_hash(t, 0, m.block_size) for t in tokens]
    try:
        for t in tokens:
            m.begin_request()
            assert m.store_exact_cache(t, _cache(96))
        assert started.wait(10)
        m.invalidate_exact(keys[:2])
        with disk._q.mutex:
            assert [item[1] for item in disk._q.queue] == [[keys[2]]]
        assert disk.serveable_prefix_write(tokens[0] + [1], 0, 0) is None
        assert keys[2] in m._exact_cache
        gate.set()
        disk.flush()
        assert not set(keys[:2]).intersection(disk._exact_index)
        assert keys[2] in disk._exact_index
        # A healthy request may publish the same exact key again.
        m.begin_request()
        assert m.store_exact_cache(tokens[0], _cache(96))
        disk.flush()
        assert keys[0] in disk._exact_index
    finally:
        gate.set()
        m.close()


def test_restart_removes_file_renamed_after_quarantine(tmp_path):
    disk = SpillDiskStore(tmp_path, namespace="t", num_workers=1)
    tokens = list(range(96))
    key = _sequence_hash(tokens, 0, 16)
    assert disk.write_now(key, tokens, 0, _cache(96), True)
    path = disk._exact_index[key]
    content = path.read_bytes()
    disk.invalidate_exact({key})
    disk.close()
    # Simulate a process exit between an active writer's rename and epoch check.
    path.write_bytes(content)
    restarted = SpillDiskStore(tmp_path, namespace="t", num_workers=1)
    try:
        assert key not in restarted._exact_index
        assert not path.exists()
    finally:
        restarted.close()


def _tiered(tmp_path):
    import time

    from yunshu_engine.apc_storage import (
        DeviceProfile,
        FileTier,
        TieredDiskStore,
        TierSpec,
    )

    disk = TieredDiskStore(tmp_path / "primary", namespace="t", num_workers=1)
    for name in ("lower1", "lower2"):
        root = tmp_path / name
        root.mkdir(exist_ok=True)
        disk.add_lower(
            FileTier(
                TierSpec(root),
                "t",
                DeviceProfile("/", 1e10, 1e10, 0, time.time()),
                cap_bytes=1 << 30,
                encoding="raw",
            )
        )
    return disk


def test_quarantine_removes_duplicates_from_every_ssd_tier(tmp_path):
    disk = _tiered(tmp_path)
    tokens = [list(range(base, base + 96)) for base in (1000, 2000)]
    keys = [_sequence_hash(t, 0, 16) for t in tokens]
    try:
        for key, ids in zip(keys, tokens, strict=True):
            assert disk.write_now(key, ids, 0, _cache(96), True)
            src = disk._exact_index[key]
            meta = disk._meta_of(src)
            for tier in disk.lower:
                assert tier.put(src, key, meta, src.stat().st_size)
        disk.invalidate_exact({keys[0]})
        assert keys[0] not in disk._exact_index
        assert keys[1] in disk._exact_index
        for tier in disk.lower:
            tier.rescan()
            assert keys[0] not in tier.index
            assert keys[1] in tier.index
    finally:
        disk.close()
    restarted = _tiered(tmp_path)
    try:
        assert keys[0] not in restarted._exact_index
        assert keys[1] in restarted._exact_index
        assert all(
            keys[0] not in t.index and keys[1] in t.index for t in restarted.lower
        )
    finally:
        restarted.close()


def test_quarantine_rejects_lower_copy_already_in_progress(tmp_path, monkeypatch):
    import os

    disk = _tiered(tmp_path)
    ids = list(range(96))
    key = _sequence_hash(ids, 0, 16)
    assert disk.write_now(key, ids, 0, _cache(96), True)
    path = disk._exact_index[key]
    meta = disk._meta_of(path)
    tier = disk.lower[0]
    started, gate = threading.Event(), threading.Event()
    original = os.replace

    def held(src, dst):
        if Path(dst).parent == tier.dir:
            started.set()
            assert gate.wait(20)
        return original(src, dst)

    monkeypatch.setattr(os, "replace", held)
    results = []
    worker = threading.Thread(
        target=lambda: results.append(tier.put(path, key, meta, path.stat().st_size))
    )
    worker.start()
    try:
        assert started.wait(10)
        disk.invalidate_exact({key})
        gate.set()
        worker.join(10)
        assert not worker.is_alive()
        assert results == [False]
        tier.rescan()
        assert key not in tier.index
    finally:
        gate.set()
        worker.join(10)
        disk.close()


def test_quarantine_cancels_warm_compression_without_losing_a_neighbor(
    tmp_path, monkeypatch
):
    from yunshu_engine.apc_warm import WarmTier

    m = _disk_mgr(tmp_path)
    m._memory_headroom = lambda: 64 << 30
    warm = m.warm = WarmTier("lossless", 1 << 20, threads=1)
    ids = [list(range(base, base + 96)) for base in (1000, 2000)]
    keys = [_sequence_hash(t, 0, m.block_size) for t in ids]
    for tokens in ids:
        m.begin_request()
        assert m.store_exact_cache(tokens, _cache(96))
    assert warm.demote(keys[1], m._exact_cache[keys[1]])
    warm.wait_idle()
    warm.drain()
    started, gate = threading.Event(), threading.Event()
    original = warm._encode_lossless

    def held(*args):
        started.set()
        assert gate.wait(20)
        return original(*args)

    monkeypatch.setattr(warm, "_encode_lossless", held)
    try:
        assert warm.demote(keys[0], m._exact_cache[keys[0]])
        assert started.wait(10)
        m.invalidate_exact({keys[0]})
        gate.set()
        warm.wait_idle()
        warm.drain()
        assert keys[0] not in warm.entries and keys[0] not in warm._inflight
        assert keys[1] in warm.entries
        assert keys[1] in m._exact_cache
    finally:
        gate.set()
        m.close()


def test_quarantine_cancels_drafter_window_writes_and_keeps_other_keys(
    tmp_path, monkeypatch
):
    import numpy as np

    from yunshu_engine.blocks import window_store as win

    monkeypatch.setattr(
        win, "_DISK", {"dir": tmp_path, "tag": "test", "budget": None, "queue": None}
    )
    monkeypatch.setattr(win, "_STORE", OrderedDict())
    monkeypatch.setattr(win, "_WRITE_EPOCHS", {})
    monkeypatch.setattr(win, "_STATE", {"budget": 1 << 20})
    keys = [win.key_for(191, [1, 2, suffix], "target") for suffix in (3, 4)]
    layers = [mx.ones((1, 3, 4), dtype=mx.bfloat16)]
    started, gate = threading.Event(), threading.Event()
    original = np.save

    def held(*args, **kwargs):
        started.set()
        assert gate.wait(20)
        return original(*args, **kwargs)

    monkeypatch.setattr(np, "save", held)
    try:
        for key in keys:
            assert win.put(key, layers, layers[0].nbytes)
            assert win.persist(key)
        assert started.wait(10)
        win.invalidate({keys[0]})
        gate.set()
        win.flush()
        assert win.get(keys[0]) is None
        assert win.get(keys[1]) is not None
        # A fresh process must also ignore bytes left by an interrupted rename.
        path = win._disk_path(keys[0])
        with path.open("wb") as stream:
            original(stream, np.array(mx.stack(layers).view(mx.uint16)))
        assert win._disk_get(keys[0]) is None
        assert not path.exists()
        assert win.put(keys[0], layers, layers[0].nbytes)
        assert win.persist(keys[0])
        win.flush()
        assert win._disk_get(keys[0]) is not None
    finally:
        gate.set()
        win.flush()


def test_bad_row_drops_its_replay_and_window_without_touching_neighbors(monkeypatch):
    from yunshu_engine.blocks import window_store as win
    from yunshu_engine.round_driver import replay

    monkeypatch.setattr(win, "_STORE", OrderedDict())
    monkeypatch.setattr(
        win, "_DISK", {"dir": None, "tag": None, "budget": None, "queue": None}
    )
    monkeypatch.setattr(replay, "_STORE", {})
    lm = TinyLM()
    driver = make(lm)
    driver.add(request(lm, prompt(4), 8))
    driver.step()
    row = driver.rows[0]
    row.window_keys = {("bad",)}
    row.replay_key = ("bad",)
    win._STORE.update({("bad",): ([], 0), ("good",): ([], 0)})
    replay._STORE.update({("bad",): object(), ("good",): object()})
    driver._emit(row, [-1], None, [])
    assert set(win._STORE) == {("good",)}
    assert set(replay._STORE) == {("good",)}


def test_disconnected_lower_tier_is_quarantined_again_after_restart(
    tmp_path, monkeypatch
):
    from yunshu_engine import apc_storage

    disk = _tiered(tmp_path)
    tokens = list(range(96))
    key = _sequence_hash(tokens, 0, 16)
    assert disk.write_now(key, tokens, 0, _cache(96), True)
    path = disk._exact_index[key]
    tier = disk.lower[0]
    assert tier.put(path, key, disk._meta_of(path), path.stat().st_size)
    unplugged = tmp_path / "unplugged"
    tier.root.rename(unplugged)
    real = apc_storage.ensure_root
    monkeypatch.setattr(
        apc_storage,
        "ensure_root",
        lambda root: False if root == tier.root else real(root),
    )
    try:
        disk.invalidate_exact({key})
        assert not tier.root.exists()
        assert key not in tier.index
    finally:
        disk.close()
    unplugged.rename(tier.root)
    restarted = _tiered(tmp_path)
    try:
        assert all(key not in t.index for t in restarted.lower)
        assert key not in restarted._exact_index
    finally:
        restarted.close()


def test_healthy_republication_does_not_deduplicate_onto_a_leased_poison_file(tmp_path):
    disk = _tiered(tmp_path)
    ids = list(range(96))
    key = _sequence_hash(ids, 0, 16)
    try:
        assert disk.write_now(key, ids, 0, _cache(96), True)
        path = disk._exact_index[key]
        with disk._leased(path):
            disk.invalidate_exact({key})
            assert path.exists()  # an existing reader keeps its inode
            assert not disk.write_now(key, ids, 0, _cache(96), True)
            assert key not in disk._exact_index
        assert not path.exists()
        assert disk.write_now(key, ids, 0, _cache(96), True)
        assert disk.load_exact_cache(key) is not None
    finally:
        disk.close()


def test_a_store_does_not_wait_for_the_cleanup_of_older_prefixes(tmp_path):
    """The hook after a write scans the tier; the quarantine lock is free meanwhile, or the MLX thread's next store waits."""
    m = _disk_mgr(tmp_path, persist_on_store=True, persist_min_gain=0)
    free = []

    def hook(*_):
        lock = m.disk._quarantine_state()[0]

        def other_thread():
            got = lock.acquire(timeout=1)
            free.append(got)
            if got:
                lock.release()

        t = threading.Thread(target=other_thread)
        t.start()
        t.join()

    m.disk.on_exact_written = hook
    ids = tuple(range(40))
    key = _sequence_hash(ids, 0, m.block_size)
    assert m.disk.write_now(key, ids, 0, _cache(40), True)
    m.disk.flush()
    assert free and all(free)
