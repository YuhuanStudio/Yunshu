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


def test_quarantined_checkpoint_drops_only_its_chunk_references(tmp_path):
    store, base = _store(tmp_path), _base()
    try:
        bad, tokens = _put(store, 300, base)
        good, good_tokens = _put(store, 300, base, tokens=tuple(range(1000, 1300)))
        before = set(_chunk_files(tmp_path))
        assert before
        store.invalidate_exact({bad})
        assert bad not in store._exact_index
        loaded_tokens, _, cache = store.load_exact_cache(good)
        assert loaded_tokens == good_tokens
        _same(cache, base, 300)
        assert set(_chunk_files(tmp_path)) <= before
    finally:
        store.close()


# --- SPEC-194: an array that runs at its own row rate (Qwen4's quarter-resolution index blocks) ---


def _qsa_base(n_max, seed=3, rate=4):
    """A fixed-length draw that every checkpoint slices: a longer turn's chunks must be the bytes of the shorter
    turn's prefix for the next turn to reuse them."""
    rng = np.random.default_rng(seed)
    return {
        "k": rng.standard_normal((1, 2, n_max, 8)).astype(np.float32),
        "v": rng.standard_normal((1, 2, n_max, 8)).astype(np.float32),
        "ik": rng.standard_normal((1, n_max, 16)).astype(np.float32),
        "pos": np.arange(n_max, dtype=np.int32)[None, :],
        "blk": rng.standard_normal((1, 1, n_max // rate, 8)).astype(np.float32),
    }


def _qsa(n, base, rate=4):
    """A Qwen4 QSA checkpoint carrying the quarter-resolution index blocks the fused-select kernel leaves on the
    cache (``index_block_keys`` and its ``index_block_ratio``): the one array that runs at its own row rate."""
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    q = QSAKVCache()
    q.update_and_fetch(
        mx.array(base["k"][:, :, :n]).astype(mx.bfloat16),
        mx.array(base["v"][:, :, :n]).astype(mx.bfloat16),
    )
    q.update_indexer(
        mx.array(base["ik"][:, :n]).astype(mx.bfloat16), mx.array(base["pos"][:, :n])
    )
    if rate:
        q.index_block_keys = mx.array(base["blk"][:, :, : n // rate]).astype(
            mx.bfloat16
        )
        q.index_block_ratio = rate
    return q


def _qsa_pair(n, base, rate=4):
    from mlx_vlm.models.cache import ArraysCache

    ac = ArraysCache(2)
    ac.cache = [mx.ones((1, 3, 4), dtype=mx.bfloat16), mx.ones((1, 2, 2, 2))]
    return [ac, _qsa(n, base, rate)]


def _put_qsa(store, n, base, rate=4, tokens=None):
    """Store one QSA checkpoint and return ``(key, tokens, the file it was written to)``."""
    from mlx_vlm.apc import _sequence_hash

    tokens = tuple(range(1, n + 1)) if tokens is None else tokens
    before = set(tmp_main_files(store))
    key = _sequence_hash(tokens, 0, BLOCK)
    assert store.write_now(key, tokens, 0, _qsa_pair(n, base, rate), True)
    store.flush()
    new = set(tmp_main_files(store)) - before
    assert len(new) == 1, new
    return key, tokens, new.pop()


def tmp_main_files(store):
    return sorted(store.dir.rglob("exact_*.safetensors"))


def _qsa_fork_base(n_max, split, seed, rate=4):
    """A conversation that agrees token for token below ``split`` and differs above it: a fork of one stored
    checkpoint. ``split`` is a whole number of chunks and of rows, so the chunks of the parent are the chunks of
    the fork and the first array that differs is a whole chunk."""
    assert split % rate == 0 and n_max % rate == 0
    base = _qsa_base(n_max, rate=rate)
    rng = np.random.default_rng(seed)
    n = n_max - split
    base["k"][:, :, split:, :] = rng.standard_normal((1, 2, n, 8)).astype(np.float32)
    base["v"][:, :, split:, :] = rng.standard_normal((1, 2, n, 8)).astype(np.float32)
    base["ik"][:, split:, :] = rng.standard_normal((1, n, 16)).astype(np.float32)
    base["blk"][:, :, split // rate :, :] = rng.standard_normal(
        (1, 1, n // rate, 8)
    ).astype(np.float32)
    return base


def _assert_cache_same(got, want):
    """Every array of a restored checkpoint against the present form: the side cache's arrays, the QSA cache's,
    and the block ratio that travels beside them."""
    from mlx_vlm.models.cache import ArraysCache

    assert len(got) == len(want) == 2
    assert isinstance(got[0], ArraysCache) and isinstance(want[0], ArraysCache)
    assert len(got[0].cache) == len(want[0].cache)
    for a, b in zip(got[0].cache, want[0].cache, strict=True):
        assert a.dtype == b.dtype and mx.array_equal(a, b)
    _assert_same(_qsa_state(got[1]), _qsa_state(want[1]))


def _shapes(path):
    """The array shapes of a safetensors file as written."""
    import json
    import struct

    with open(path, "rb") as fh:
        size = struct.unpack("<Q", fh.read(8))[0]
        header = json.loads(fh.read(size))
    return {k: v["shape"] for k, v in header.items() if k != "__metadata__"}, header


def _chunked_of(path):
    import json

    return json.loads(_shapes(path)[1]["__metadata__"][apc_chunks.META_KEY])


def _qsa_state(cache):
    from mlx_vlm.models.qwen4_exp.language import QSAKVCache

    assert type(cache) is QSAKVCache
    return [a for a in cache.state if a is not None]


def _assert_same(got, want):
    assert len(got) == len(want)
    for a, b in zip(got, want, strict=True):
        if not hasattr(
            b, "shape"
        ):  # the block ratio travels through the tree as a scalar
            assert a == b
            continue
        assert a.dtype == b.dtype and mx.array_equal(a, b)


def test_a_rate_array_is_cut_on_its_own_rows(tmp_path):
    """SPEC-194 row 1: Qwen4's block summaries run one row per four tokens, so they are cut and shared on their own
    rows (S / rate each) instead of being rewritten whole at every store."""
    store = _store(tmp_path)
    base = _qsa_base(400)
    key, tokens, path = _put_qsa(
        store, 300, base
    )  # 4 chunks of 64 tokens + a 44-token tail, 75 block rows
    man = _chunked_of(path)
    assert man["rates"] == {"c1_t4": [4, 75]}
    assert man["axes"]["c1_t4"] == 2  # its own axis, not a token axis
    assert man["axes"]["c1_t0"] == 2
    for p in _chunk_files(tmp_path):
        shapes, _ = _shapes(p)
        assert shapes["c1_t4"] == [1, 1, S // 4, 8]  # 16 rows a chunk, not 64
        assert shapes["c1_t0"] == [1, 2, S, 8]
    main, _ = _shapes(path)
    assert main["c1_t4"] == [1, 1, 75 - 4 * (S // 4), 8]  # the 11 rows past the chunks
    assert main["c1_t0"] == [1, 2, 300 - 4 * S, 8]
    got, extra, cache = store.load_exact_cache(key, prefix_len=len(tokens))
    assert got == tokens and extra == 0
    _assert_same(_qsa_state(cache[1]), _qsa_state(_qsa(300, base)))


def test_a_fixed_state_array_of_the_same_length_is_not_cut(tmp_path):
    """The rate is declared by the cache, never read off a length: at n = 32768 a block array has n // 4 rows and so
    does Qwen4's fixed-size recurrent state (c0_s0, 8192 rows), and cutting that one would share state across
    checkpoints of different lengths."""
    from mlx_vlm.apc import _sequence_hash
    from mlx_vlm.models.cache import ArraysCache

    store = _store(tmp_path)
    base = _qsa_base(400)
    n = 300
    tokens = tuple(range(1, n + 1))
    ac = ArraysCache(2)
    ac.cache = [
        mx.ones(
            (1, 3, n // 4), dtype=mx.bfloat16
        ),  # fixed size, exactly n // rate rows
        mx.ones((1, 2, 2, 2)),
    ]
    key = _sequence_hash(tokens, 0, BLOCK)
    assert store.write_now(key, tokens, 0, [ac, _qsa(n, base)], True)
    store.flush()
    path = tmp_main_files(store)[0]
    man = _chunked_of(path)
    assert man["rates"] == {"c1_t4": [4, 75]}
    assert "c0_s0" not in man["axes"]  # written whole, at its own 75 rows
    main, _ = _shapes(path)
    assert main["c0_s0"] == [1, 3, 75]
    _, _, cache = store.load_exact_cache(key, prefix_len=n)
    assert mx.array_equal(cache[0].cache[0], ac.cache[0])


def test_the_next_turn_of_a_rate_checkpoint_reuses_its_block_chunks(tmp_path):
    store = _store(tmp_path)
    base = _qsa_base(512)
    _put_qsa(store, 300, base)
    chunks_before = set(_chunk_files(tmp_path))
    n = 300 + S
    key, _, path = _put_qsa(store, n, base)  # 5 chunks: the first four shared, one new
    assert len(set(_chunk_files(tmp_path)) - chunks_before) == 1
    man = _chunked_of(path)
    assert man["rates"] == {"c1_t4": [4, n // 4]}
    new, _ = _shapes(sorted(set(_chunk_files(tmp_path)) - chunks_before)[0])
    assert new["c1_t4"] == [1, 1, S // 4, 8]  # 16 rows, not the whole 91
    main, _ = _shapes(path)
    assert main["c1_t4"] == [1, 1, n // 4 - 5 * (S // 4), 8]
    _assert_same(
        _qsa_state(store.load_exact_cache(key, prefix_len=n)[2][1]),
        _qsa_state(_qsa(n, base)),
    )


def test_a_padded_restore_does_not_pad_the_block_array(tmp_path):
    """The fused-select kernel reuses the cached blocks only while their count is <= the complete blocks of the
    prompt, so a capacity pad on a rate array would silently turn every block off after a restore."""
    store = _store(tmp_path)
    base = _qsa_base(400)
    key, tokens, _ = _put_qsa(store, 300, base)
    _, _, cache = store.load_exact_cache(
        key, prefix_len=len(tokens), min_capacity_tokens=400
    )
    keys, values, ikeys, ipos, blocks, ratio = list(cache[1].state)
    wkeys, wvalues, wikeys, wipos, wblocks, wratio = list(_qsa(300, base).state)
    assert ratio == wratio == 4  # the declared rate, restored as it was stored
    assert (
        keys.shape[2] == 512
    )  # the per-token arrays carry upstream's zero pad, as they always did
    assert mx.array_equal(keys[..., :300, :], wkeys)
    assert mx.array_equal(values[..., :300, :], wvalues)
    assert mx.array_equal(ikeys[:, :300], wikeys)
    assert mx.array_equal(ipos[:, :300], wipos)
    # the pad stops at the tokens: a rate array is never padded past n // rate rows, or the kernel's block-reuse
    # gate (shape[2] <= the complete blocks of the prompt) would turn every block off after this restore
    assert tuple(blocks.shape) == (1, 1, 75, 8)
    assert mx.array_equal(blocks, wblocks)


def test_a_length_the_rate_does_not_divide_keeps_its_rest_in_the_tail(tmp_path):
    """302 tokens are not a multiple of four, and that is no reason to write the block array whole: the chunks still
    take whole rows (four of them, S // 4 = 16 rows each) and the 11 rows past the last chunk border stay in this
    checkpoint's own file, exactly as the tokens of a chunk's tail do for a per-token array. The two tokens of an
    incomplete last row are in no array to begin with -- the cache holds 302 // 4 rows."""
    store = _store(tmp_path)
    base = _qsa_base(400)
    n = 302
    key, _, path = _put_qsa(store, n, base)
    man = _chunked_of(path)
    assert man["rates"] == {"c1_t4": [4, 75]}
    assert "c1_t4" in man["axes"]
    main, _ = _shapes(path)
    assert main["c1_t4"] == [
        1,
        1,
        75 - 4 * (S // 4),
        8,
    ]  # the 11 rows past the chunks, not the whole 75
    _assert_same(
        _qsa_state(store.load_exact_cache(key, prefix_len=n)[2][1]),
        _qsa_state(_qsa(n, base)),
    )


def test_a_length_whose_rows_end_on_a_chunk_border_keeps_the_blocks_whole(tmp_path):
    """257 tokens: whole chunks' worth of rows and not one row past them. This is the one length a chunk cannot take --
    the tail array would be empty and a safetensors file cannot hold a zero-extent array -- so the block array goes
    back to being written whole, as every checkpoint without a rate always did. Three lengths in CHUNK_TOKENS."""
    store = _store(tmp_path)
    base = _qsa_base(400)
    n = 4 * S + 1
    key, _, path = _put_qsa(store, n, base)
    man = _chunked_of(path)
    assert "rates" not in man
    assert "c1_t4" not in man["axes"]
    main, _ = _shapes(path)
    assert main["c1_t4"] == [1, 1, n // 4, 8]
    _assert_same(
        _qsa_state(store.load_exact_cache(key, prefix_len=n)[2][1]),
        _qsa_state(_qsa(n, base)),
    )


def test_a_reader_that_does_not_know_rates_refuses_the_file(tmp_path, monkeypatch):
    """A version that does not know the ``rates`` field pieces the same arrays out at n rows, the lengths do not add
    up, and the checkpoint is refused: a miss, never a wrong restore."""
    store = _store(tmp_path)
    base = _qsa_base(400)
    key, tokens, _ = _put_qsa(store, 300, base)
    real = apc_chunks.read_info

    def old_reader(metadata):
        info = real(metadata)
        if info:
            info.pop("rates", None)
        return info

    monkeypatch.setattr(apc_chunks, "read_info", old_reader)
    assert store.load_exact_cache(key, prefix_len=len(tokens)) is None
    monkeypatch.setattr(apc_chunks, "read_info", real)
    assert store.load_exact_cache(key, prefix_len=len(tokens)) is not None


def test_store_then_five_appends_then_a_restart_restores_bit_for_bit(tmp_path):
    """SPEC-194's proof, its whole line: store a Qwen4 checkpoint, append five times, restart the process, restore.
    Every array of every length of the chain comes back bit for bit equal to the present form, with the
    quarter-resolution blocks cut on their own rows the whole way."""
    store = _store(tmp_path)
    base = _qsa_base(300 + 5 * S)
    chain = []
    for i in range(6):  # the first store, then five appends of one chunk each
        n = 300 + i * S
        key, _, _ = _put_qsa(store, n, base)
        chain.append((key, n))
    assert (
        len(_chunk_files(tmp_path)) == 4 + 5
    )  # one new chunk per append, blocks included
    again = _store(
        tmp_path
    )  # a restart: the index and the lineage are rebuilt from the files
    for key, n in chain:
        got, extra, cache = again.load_exact_cache(key, prefix_len=n)
        assert got == tuple(range(1, n + 1)) and extra == 0
        _assert_cache_same(cache, _qsa_pair(n, base))


def test_a_chain_survives_the_eviction_of_every_earlier_turn(tmp_path):
    """The parent of a lineage is gone (dropped, evicted, garbage collected): the turn that grew out of it still
    restores, because the chunks it needs are its own by content, not by reference to the parent."""
    store = _store(tmp_path)
    base = _qsa_base(300 + 5 * S)
    chain = []
    for i in range(6):
        n = 300 + i * S
        key, _, _ = _put_qsa(store, n, base)
        chain.append((key, n))
    for key, _ in chain[:-1]:
        assert store.drop_exact(key)
    assert len(_chunk_files(tmp_path)) == 9  # the last turn holds all of them
    again = _store(tmp_path)
    key, n = chain[-1]
    got, _, cache = again.load_exact_cache(key, prefix_len=n)
    assert got == tuple(range(1, n + 1))
    _assert_cache_same(cache, _qsa_pair(n, base))


def test_a_fork_of_a_rate_checkpoint_restores_both_ways(tmp_path):
    """Two continuations of one stored prefix: the chunks below the fork are shared, the chunks above it belong to
    each fork alone, and a restart restores either of them bit for bit -- never the other's."""
    store = _store(tmp_path)
    n = 4 * S + 2 * S
    split = 4 * S  # a whole number of chunks and of block rows
    head = tuple(range(1, split + 1))
    _put_qsa(store, split, _qsa_base(n), tokens=head)
    arms = {}
    for seed, first in ((11, 1000), (12, 2000)):
        tokens = head + tuple(range(first, first + 2 * S))
        key, _, _ = _put_qsa(store, n, _qsa_fork_base(n, split, seed), tokens=tokens)
        arms[key] = (n, tokens, _qsa_fork_base(n, split, seed))
    again = _store(tmp_path)
    for key, (n, tokens, want_base) in arms.items():
        got, _, cache = again.load_exact_cache(key, prefix_len=n)
        assert got == tokens
        _assert_cache_same(cache, _qsa_pair(n, want_base))


def test_a_missing_chunk_file_refuses_a_checkpoint_and_a_refill_replaces_it(tmp_path):
    """A chunk file is gone (a disk fault, a manual delete, a half-finished eviction): the checkpoint is refused --
    a miss, never a wrong restore -- and the next store of the same tokens comes back bit for bit."""
    store = _store(tmp_path)
    base = _qsa_base(300 + 2 * S)
    n = 300 + 2 * S
    key, _, _ = _put_qsa(store, n, base)
    _chunk_files(tmp_path)[1].unlink()
    again = _store(tmp_path)  # the start scan finds the hole
    assert key not in again._exact_index
    assert again.load_exact_cache(key, prefix_len=n) is None
    key2, _, _ = _put_qsa(again, n, base)  # prefilled again from the live cache
    got, _, cache = again.load_exact_cache(key2, prefix_len=n)
    assert got == tuple(range(1, n + 1))
    _assert_cache_same(cache, _qsa_pair(n, base))


def test_the_estimate_is_within_five_percent_of_what_is_written(tmp_path, monkeypatch):
    """SPEC-194 row 3, at the production chunk size: a 40,960-token base grown by 512 and by 8192 tokens. The bytes
    the store really put on the SSD against the estimate made before it -- the token list is part of a chunked file
    and no array estimate ever counted it."""
    from mlx_vlm.apc import _sequence_hash

    monkeypatch.setattr(apc_chunks, "CHUNK_TOKENS", 16384)
    store = _store(tmp_path)
    n = 40960
    base = _qsa_base(n + 8192)
    _put_qsa(store, n, base)
    for grow in (512, 8192):
        m = n + grow
        tokens = tuple(range(1, m + 1))
        cache = _qsa_pair(m, base)
        est = store.estimate_append_bytes(cache, m, n, tokens)
        before = store.written_bytes
        key = _sequence_hash(tokens, 0, BLOCK)
        assert store.write_now(key, tokens, 0, cache, True)
        store.flush()
        written = store.written_bytes - before
        assert abs(est - written) <= 0.05 * written, (grow, est, written)
