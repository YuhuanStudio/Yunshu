"""APC SSD tier, shared chunks (apc_chunks): a long checkpoint's full per-token ranges live in content-addressed chunk
files, so the next turn of a conversation writes only what is new, and a restore is the stored checkpoint bit for bit."""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine import apc_chunks
from yunshu_engine.apc import disk_budget
from yunshu_engine.apc_manager import SpillDiskStore

S = 64
BLOCK = 16


@pytest.fixture(autouse=True)
def _small_chunks(monkeypatch):
    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", S)


def _rows(n, seed, heads=2, dim=8):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((1, heads, n, dim)).astype(np.float32)


def _cache(k, v, idx):
    """A hybrid checkpoint (recurrent state + attention K/V + a per-token side array), never prefix-trimmable."""
    from mlx_vlm.models.cache import ArraysCache, KVCache

    n = k.shape[2]
    kv = KVCache()
    kv.keys = mx.array(k).astype(mx.bfloat16)
    kv.values = mx.array(v).astype(mx.bfloat16)
    kv.offset = n
    ac = ArraysCache(2)
    ac.cache = [mx.array(idx[:, :n]).astype(mx.int32), mx.ones((1, 2, 2, 2))]
    return [ac, kv]


def _base(n_max=400, seed=0):
    k, v = _rows(n_max, seed), _rows(n_max, seed + 1)
    idx = np.arange(n_max, dtype=np.int32)[None, :] * 3
    return k, v, idx


def _store(tmp_path, cap=0, chunks=True):
    store = SpillDiskStore(tmp_path, namespace="ns", num_workers=1)
    budget = disk_budget.DiskBudget(
        tmp_path, cap_bytes=cap, reserve_pct=0.0, reserve_min_bytes=0
    )
    store.attach_budget(budget)
    if chunks:
        store.enable_chunks()
    return store


def _put(store, n, base, tokens=None):
    from mlx_vlm.apc import _sequence_hash

    k, v, idx = base
    tokens = tuple(range(1, n + 1)) if tokens is None else tokens
    key = _sequence_hash(tokens, 0, BLOCK)
    assert store.write_now(key, tokens, 0, _cache(k[:, :, :n], v[:, :, :n], idx), True)
    store.flush()
    return key, tokens


def _chunk_files(tmp_path):
    return sorted(p for p in tmp_path.rglob(f"*{apc_chunks.SUFFIX}"))


def _same(loaded, base, n):
    k, v, idx = base
    ac, kv = loaded
    assert kv.offset == n
    assert mx.array_equal(
        kv.keys[..., :n, :], mx.array(k[:, :, :n]).astype(mx.bfloat16)
    )
    assert mx.array_equal(
        kv.values[..., :n, :], mx.array(v[:, :, :n]).astype(mx.bfloat16)
    )
    assert mx.array_equal(ac.cache[0][:, :n], mx.array(idx[:, :n]).astype(mx.int32))


def test_a_chunked_checkpoint_restores_bit_for_bit(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)  # 4 full chunks + a 44-token tail
    assert len(_chunk_files(tmp_path)) == 4
    got_tokens, extra, cache = store.load_exact_cache(key, prefix_len=len(tokens))
    assert got_tokens == tokens and extra == 0
    _same(cache, base, 300)


def test_a_chunked_restore_is_built_at_its_padded_capacity(tmp_path):
    store, base = _store(tmp_path), _base()
    key, tokens = _put(store, 300, base)
    _, _, cache = store.load_exact_cache(
        key, prefix_len=len(tokens), min_capacity_tokens=300 + 100
    )
    _same(cache, base, 300)
    kv = cache[1]
    assert (
        kv.keys.shape[2] == 512 and kv.values.shape[2] == 512
    )  # (300 + 100) rounded up to the step
    assert not bool(
        mx.any(kv.keys[..., 300:, :] != 0).item()
    )  # the pad is zeros, as the upstream pad would be


def test_the_next_turn_writes_only_its_new_ranges(tmp_path):
    store, base = _store(tmp_path), _base()
    _put(store, 200, base)  # chunks 0-2
    before = set(_chunk_files(tmp_path))
    key, tokens = _put(
        store, 300, base
    )  # the same rows grown: chunks 0-2 shared, chunk 3 new
    after = set(_chunk_files(tmp_path))
    assert before < after and len(after - before) == 1
    _same(store.load_exact_cache(key, prefix_len=300)[2], base, 300)


def test_dropping_the_older_turn_keeps_the_chunks_the_newer_one_needs(tmp_path):
    store, base = _store(tmp_path), _base()
    old, _ = _put(store, 200, base)
    new, _ = _put(store, 300, base)
    assert store.drop_exact(old)
    assert len(_chunk_files(tmp_path)) == 4
    _same(store.load_exact_cache(new, prefix_len=300)[2], base, 300)
    assert store.drop_exact(new)
    assert _chunk_files(tmp_path) == []  # nothing references them any more


def test_the_same_tokens_with_different_bytes_share_nothing(tmp_path):
    # a range recomputed cold differs in its last bits: it must not reuse the other run's chunk
    store = _store(tmp_path)
    a, b = _base(seed=0), _base(seed=7)
    _put(store, 200, a)
    _put(
        store, 200, b, tokens=tuple(range(1, 201)) + ()
    )  # same tokens, other bytes, same key: replaces the file
    key, _ = _put(store, 300, b)
    _same(store.load_exact_cache(key, prefix_len=300)[2], b, 300)


def test_a_chunk_the_budget_evicts_takes_its_checkpoints_with_it(tmp_path):
    store, base = _store(tmp_path), _base()
    key, _ = _put(store, 300, base)
    victim = _chunk_files(tmp_path)[0]
    assert store._evict_path(victim)
    assert key not in store._exact_index
    assert store.load_exact_cache(key, prefix_len=300) is None  # cold, not wrong state
    assert _chunk_files(tmp_path) == []


def test_a_restart_rebuilds_references_and_drops_what_is_broken(tmp_path):
    store, base = _store(tmp_path), _base()
    key, _ = _put(store, 300, base)
    orphan = apc_chunks.chunk_path(store.dir, "0" * 32)
    orphan.write_bytes(b"x")
    again = _store(tmp_path)
    assert not orphan.exists()
    _same(again.load_exact_cache(key, prefix_len=300)[2], base, 300)
    # a checkpoint whose chunk vanished is dropped at the next start
    _chunk_files(tmp_path)[0].unlink()
    third = _store(tmp_path)
    assert key not in third._exact_index


def test_off_writes_one_file_per_checkpoint(tmp_path):
    store, base = _store(tmp_path, chunks=False), _base()
    key, _ = _put(store, 300, base)
    assert _chunk_files(tmp_path) == []
    _same(store.load_exact_cache(key, prefix_len=300)[2], base, 300)


def test_a_short_checkpoint_stays_one_file(tmp_path):
    store, base = _store(tmp_path), _base()
    _put(store, 2 * S - 1, base)
    assert _chunk_files(tmp_path) == []


def test_the_budget_counts_chunks(tmp_path):
    store, base = _store(tmp_path), _base()
    _put(store, 300, base)
    used = store.budget.used()
    assert used == sum(
        p.stat().st_size
        for p in tmp_path.rglob("*")
        if p.suffix in (".safetensors", ".apcchunk")
    )


def test_mlx_temp_names_are_temps():
    assert disk_budget.is_tmp("exact_ab.73666-516218236928.safetensors.tmp1486083945")
    assert not disk_budget.is_tmp("exact_ab.safetensors")


def test_a_qwen4_qsa_checkpoint_restores_bit_for_bit(tmp_path):
    """The production layout: QSAKVCache entries serialized as upstream 'checkpoint' trees (K, V, indexer keys,
    indexer positions per token)."""
    from mlx_vlm.apc import _sequence_hash
    from mlx_vlm.models.cache import ArraysCache
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    n = 300
    k, v, _ = _base()
    rng = np.random.default_rng(3)
    ik = mx.array(rng.standard_normal((1, n, 16)).astype(np.float32)).astype(
        mx.bfloat16
    )
    pos = mx.arange(n, dtype=mx.int32)[None, :]
    qsa = QSAKVCache()
    qsa.update_and_fetch(
        mx.array(k[:, :, :n]).astype(mx.bfloat16),
        mx.array(v[:, :, :n]).astype(mx.bfloat16),
    )
    qsa.update_indexer(ik, pos)
    ac = ArraysCache(2)
    ac.cache = [mx.ones((1, 3, 4), dtype=mx.bfloat16), mx.ones((1, 2, 2, 2))]
    want = [a for a in qsa.state if a is not None]
    mx.eval(want)

    store = _store(tmp_path)
    tokens = tuple(range(1, n + 1))
    key = _sequence_hash(tokens, 0, BLOCK)
    assert store.write_now(key, tokens, 0, [ac, qsa], True)
    store.flush()
    assert (
        len(_chunk_files(tmp_path)) == 4
    )  # K, V, indexer keys and positions all chunked
    _, _, cache = store.load_exact_cache(key, prefix_len=n)
    got = [a for a in cache[1].state if a is not None]
    assert type(cache[1]) is QSAKVCache and len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        assert a.dtype == b.dtype and mx.array_equal(a, b)


def test_the_admission_probe_counts_the_qsa_indexer():
    """generic.cache_arrays (what measure_cache_cost sums) includes a QSA cache's indexer arrays."""
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    from yunshu_engine.round_driver.generic import cache_arrays

    qsa = QSAKVCache()
    qsa.update_and_fetch(
        mx.zeros((1, 2, 8, 4), mx.bfloat16), mx.zeros((1, 2, 8, 4), mx.bfloat16)
    )
    qsa.update_indexer(
        mx.zeros((1, 8, 16), mx.bfloat16), mx.arange(8, dtype=mx.int32)[None, :]
    )
    got = cache_arrays([qsa])
    # by shape and type: once a Qwen4 model was loaded in the process, ``index_keys`` is a new view at each look
    seen = [(a.shape, a.dtype) for a in got]
    for want in (qsa.index_keys, qsa.index_position_ids):
        assert (want.shape, want.dtype) in seen


# --- chunk lineage (SPEC-16): a later turn reuses chunk ids without hashing their bytes ---


def _count_ids(monkeypatch):
    calls = []
    real = apc_chunks.chunk_id

    def counting(tensors):
        calls.append(1)
        return real(tensors)

    monkeypatch.setattr(apc_chunks, "chunk_id", counting)
    return calls


def test_lineage_reuse_hashes_only_the_new_chunks(tmp_path, monkeypatch):
    store, base = _store(tmp_path), _base()
    _put(store, 200, base)  # chunks 0-2
    calls = _count_ids(monkeypatch)
    _put(
        store, 300, base
    )  # chunks 0-3: 0-2 from lineage, one safety hash of chunk 2, chunk 3 hashed
    assert len(calls) == 2  # on main: 4


def test_a_lineage_reused_store_restores_bit_for_bit(tmp_path):
    store, base = _store(tmp_path), _base()
    _put(store, 200, base)
    key, _ = _put(store, 400, base)
    _same(store.load_exact_cache(key, prefix_len=400)[2], base, 400)


def test_lineage_does_not_reuse_a_prefix_whose_bytes_differ(tmp_path, monkeypatch):
    store = _store(tmp_path)
    a, b = _base(seed=0), _base(seed=7)
    _put(store, 200, a)
    calls = _count_ids(monkeypatch)
    key, _ = _put(
        store, 300, b
    )  # same token prefix, other bytes: the safety hash catches it, all 4 hashed
    assert len(calls) == 1 + 4
    _same(store.load_exact_cache(key, prefix_len=300)[2], b, 300)


def test_evicting_a_chunk_invalidates_its_lineage(tmp_path, monkeypatch):
    store, base = _store(tmp_path), _base()
    _put(store, 200, base)
    store._evict_path(
        _chunk_files(tmp_path)[0]
    )  # takes the checkpoint with it and forgets the chunk
    assert not store._lineage.by_key or all(
        apc_chunks.chunk_path(tmp_path, c).exists()
        for c in store._lineage.by_key.values()
    )
    calls = _count_ids(monkeypatch)
    key, _ = _put(store, 300, base)
    assert len(calls) == 4  # nothing reused
    _same(store.load_exact_cache(key, prefix_len=300)[2], base, 300)


def test_the_disk_reserve_gates_the_new_bytes_not_the_logical_size(
    tmp_path, monkeypatch
):
    """Production 12-12 06:39-06:50: 36-43 GiB free against a 27.9 GiB reserve refused every 360-800K-token turn for
    its logical size (up to 20 GB) though shared chunks wrote only a few GiB; the next turns found nothing on the SSD."""
    store, base = _store(tmp_path), _base()
    _put(store, 200, base)  # chunks 0-2
    from mlx_vlm.apc import _cache_nbytes

    k, v, idx = base
    logical = _cache_nbytes(_cache(k[:, :, :300], v[:, :, :300], idx))
    asked: list[int] = []

    def allow(size):  # room for a chunk or two, not for the whole checkpoint
        asked.append(int(size))
        return int(size) < logical // 2

    monkeypatch.setattr(store.budget, "allow_write", allow)
    key, tokens = _put(store, 300, base)  # chunk 3 + the tail are new
    assert max(asked) < logical // 2
    _same(store.load_exact_cache(key, prefix_len=300)[2], base, 300)


def test_a_chunked_write_refused_by_the_reserve_leaves_no_orphan_chunks(
    tmp_path, monkeypatch
):
    from mlx_vlm.apc import _sequence_hash

    store, base = _store(tmp_path), _base()
    _put(store, 200, base)
    before = set(_chunk_files(tmp_path))
    calls = {"n": 0}

    def allow(
        size,
    ):  # the upfront check and the first new chunk pass, the next file is refused
        calls["n"] += 1
        return calls["n"] <= 2

    monkeypatch.setattr(store.budget, "allow_write", allow)
    k, v, idx = base
    tokens = tuple(range(1, 301))
    key = _sequence_hash(tokens, 0, BLOCK)
    assert not store.write_now(
        key, tokens, 0, _cache(k[:, :, :300], v[:, :, :300], idx), True
    )
    store.flush()
    assert set(_chunk_files(tmp_path)) == before
