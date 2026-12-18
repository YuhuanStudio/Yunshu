"""APC SSD tier (SpillDiskStore): corrupt, torn or foreign checkpoints invalidate and
fall back cold, never crash a request or serve wrong state (R07); a state that does not
fit the live model is rejected (R06)."""

from __future__ import annotations

import os

import mlx.core as mx
import pytest

from yunshu_engine.apc_manager import SpillDiskStore, check_loaded_cache

TOKENS = tuple(range(1, 33))
BLOCK = 16


def _cache(n=32, heads=2, dim=4):
    from mlx_vlm.models.cache import ArraysCache, KVCache

    kv = KVCache()
    kv.keys = mx.ones((1, heads, n, dim), dtype=mx.bfloat16)
    kv.values = mx.ones((1, heads, n, dim), dtype=mx.bfloat16) * 2
    kv.offset = n
    ac = ArraysCache(2)
    ac.cache = [mx.ones((1, 3, 4), dtype=mx.bfloat16), mx.ones((1, 2, 2, 2))]
    return [ac, kv]


def _store(tmp_path):
    return SpillDiskStore(tmp_path, namespace="ns", num_workers=1)


def _put(store, tokens=TOKENS):
    from mlx_vlm.apc import _sequence_hash

    key = _sequence_hash(tuple(tokens), 0, BLOCK)
    assert store.write_now(key, tokens, 0, _cache(len(tokens)), True)
    store.flush()
    return key


def _load(store, key, tokens=TOKENS):
    return store.load_exact_cache(key, prefix_len=len(tokens))


def test_roundtrip_baseline(tmp_path):
    store = _store(tmp_path)
    key = _put(store)
    tokens, extra, cache = _load(store, key)
    assert tokens == TOKENS and extra == 0 and len(cache) == 2
    assert check_loaded_cache(tokens, cache, None, kv_heads=2, head_dim=4)


def _path(store, key):
    return store._exact_index[key]


def _gone(store, key, path):
    assert _load(store, key) is None
    assert not path.exists()
    assert key not in store._exact_index
    assert _load(store, key) is None  # never retried


def test_truncated_file_invalidates(tmp_path):
    store = _store(tmp_path)
    key = _put(store)
    path = _path(store, key)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) - 40])
    store._header_cache.clear()
    _gone(store, key, path)
    assert store.invalidated == 1


def test_garbage_header_invalidates(tmp_path):
    store = _store(tmp_path)
    key = _put(store)
    path = _path(store, key)
    path.write_bytes(os.urandom(512))
    store._header_cache.clear()
    assert _load(store, key) is None  # header unreadable: cold, no exception
    assert key not in store._exact_index


def test_load_exceptions_are_contained(tmp_path, monkeypatch):
    store = _store(tmp_path)
    key = _put(store)
    path = _path(store, key)

    def boom(self, *a, **k):
        raise RuntimeError("corrupt dtype")

    monkeypatch.setattr(SpillDiskStore.__mro__[1], "load_exact_cache", boom)
    assert _load(store, key) is None
    assert not path.exists()


def test_dropped_load_logs_the_exception_text_and_traceback(
    tmp_path, monkeypatch, caplog
):
    store = _store(tmp_path)
    key = _put(store)

    def boom(self, *a, **k):
        raise RuntimeError("[load] Failed to open file xyz.safetensors")

    monkeypatch.setattr(SpillDiskStore.__mro__[1], "load_exact_cache", boom)
    with caplog.at_level("WARNING"):
        assert _load(store, key) is None
    text = "\n".join(r.getMessage() for r in caplog.records)
    assert "Failed to open file xyz.safetensors" in text
    assert any(r.exc_info for r in caplog.records)


def test_metal_insufficient_memory_keeps_the_file(tmp_path, monkeypatch):
    store = _store(tmp_path)
    key = _put(store)
    path = _path(store, key)

    def boom(self, *a, **k):
        raise RuntimeError(
            "[METAL] Command buffer execution failed: Insufficient Memory "
            "(00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"
        )

    monkeypatch.setattr(SpillDiskStore.__mro__[1], "load_exact_cache", boom)
    assert _load(store, key) is None
    assert path.exists() and key in store._exact_index


def test_index_failures_go_cold(tmp_path, monkeypatch):
    store = _store(tmp_path)
    _put(store)

    def boom(self, *a, **k):
        raise OSError("disk went away")

    monkeypatch.setattr(SpillDiskStore.__mro__[1], "find_exact_prefix", boom)
    assert store.find_exact_prefix(TOKENS, extra_hash=0) is None
    monkeypatch.setattr(SpillDiskStore.__mro__[1], "load_layer_major_prefix", boom)
    assert store.load_layer_major_prefix([1, 2]) is None


@pytest.mark.parametrize(
    "template_kwargs",
    [
        {"kv_heads": 4},  # another model's attention geometry
        {"head_dim": 8},
    ],
)
def test_validator_rejects_foreign_geometry(tmp_path, template_kwargs):
    store = _store(tmp_path)
    store.validator = lambda tokens, cache: check_loaded_cache(
        tokens, cache, None, **template_kwargs
    )
    key = _put(store)
    path = _path(store, key)
    _gone(store, key, path)


def test_validator_rejects_wrong_layer_structure(tmp_path):
    from mlx_vlm.models.cache import KVCache

    store = _store(tmp_path)
    store.validator = lambda tokens, cache: check_loaded_cache(
        tokens,
        cache,
        [KVCache(), KVCache()],  # model expects two attention layers
    )
    key = _put(store)
    _gone(store, key, _path(store, key))


def test_validator_exception_counts_as_invalid(tmp_path):
    store = _store(tmp_path)

    def raising(tokens, cache):
        raise ValueError("bad")

    store.validator = raising
    key = _put(store)
    _gone(store, key, _path(store, key))


def test_check_loaded_cache_cases():
    toks = tuple(range(32))
    good = _cache()
    assert check_loaded_cache(toks, good)
    assert not check_loaded_cache(toks, [])
    assert not check_loaded_cache((), good)
    short = _cache()
    short[1].offset = 40  # more than tokens / than the keys hold
    assert not check_loaded_cache(toks, short)
    zero = _cache()
    zero[1].offset = 0
    assert not check_loaded_cache(toks, zero)
    batched = _cache()
    batched[1].keys = mx.ones((2, 2, 32, 4), dtype=mx.bfloat16)
    batched[1].values = batched[1].keys
    assert not check_loaded_cache(toks, batched)
    mixed = _cache()
    mixed[1].values = mixed[1].values.astype(mx.float16)
    assert not check_loaded_cache(toks, mixed)
    flat = _cache()
    flat[0].cache[0] = mx.ones((4,))
    assert not check_loaded_cache(toks, flat)


def test_mtp_drafting_checkpoint_passes_with_the_head_layers(tmp_path):
    """The round driver's MTP drafting checkpoints carry the head's KV after the target's
    layers: read back from disk they must not be dropped as foreign (gate
    agent.restart_idle 0.1.7: 0 of 41375 cached after a restart)."""
    import json

    from mlx_vlm.models.cache import ArraysCache, KVCache

    from yunshu_engine.mtp_checkpoint import mtp_head_layers

    toks = tuple(range(32))
    template = [ArraysCache(2), KVCache()]
    head = _cache()[1]
    with_head = _cache() + [head]
    assert check_loaded_cache(toks, _cache(), template, 2, 4, head_layers=1)
    assert check_loaded_cache(toks, with_head, template, 2, 4, head_layers=1)
    # without a head (or with a wrong count) the extra layer is still foreign
    assert not check_loaded_cache(toks, with_head, template, 2, 4)
    assert not check_loaded_cache(
        toks, with_head + [head], template, 2, 4, head_layers=1
    )
    # a head layer is plain KV with the target's geometry and offset
    assert not check_loaded_cache(toks, _cache() + [_cache()[0]], template, 2, 4, 1)
    wide = _cache(heads=3)[1]
    assert not check_loaded_cache(toks, _cache() + [wide], template, 2, 4, 1)

    ckpt = tmp_path / "m"
    ckpt.mkdir()
    (ckpt / "config.json").write_text(
        json.dumps({"text_config": {"mtp_num_hidden_layers": 1}})
    )
    assert mtp_head_layers(str(ckpt)) == 1
    (ckpt / "config.json").write_text("{}")
    assert mtp_head_layers(str(ckpt)) == 0
    assert mtp_head_layers(str(tmp_path / "missing")) == 0


def test_namespace_follows_checkpoint_identity(tmp_path):
    from yunshu_engine.engine import Engine

    ckpt = tmp_path / "m"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "tokenizer.json").write_text("{}")
    (ckpt / "model.safetensors").write_bytes(b"a" * 10)
    eng = Engine.__new__(Engine)
    eng._model_path = str(ckpt)
    first = eng._apc_disk_namespace()
    (ckpt / "tokenizer.json").write_text('{"changed": true}')
    second = eng._apc_disk_namespace()
    assert second != first  # tokenizer revision
    (ckpt / "model.safetensors").write_bytes(b"b" * 11)
    assert eng._apc_disk_namespace() != second  # weights replaced in place


def test_apc_keys_depend_on_the_checkpoint(tmp_path):
    """Same prompt, same shapes, different checkpoint identity: the APC extra hash (what
    every RAM / SSD entry is keyed with) differs, via mlx-vlm's apc_key_dependencies."""
    from mlx_vlm.apc import semantic_extra_hash

    from yunshu_engine.engine import Engine

    class LM:
        pass

    def salt(model_dir):
        eng = Engine.__new__(Engine)
        eng._model_path = str(model_dir)
        eng._apc_backend = None
        lm = LM()
        eng._install_apc_identity(lm)
        return semantic_extra_hash(image_hash=0, media={"audio": None}, model=lm)

    ckpt = tmp_path / "m"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "model.safetensors").write_bytes(b"a" * 10)
    before = salt(ckpt)
    assert salt(ckpt) == before
    (ckpt / "model.safetensors").write_bytes(b"b" * 10)
    os.utime(ckpt / "model.safetensors", ns=(1, 2))
    assert salt(ckpt) != before


def test_rotating_checkpoint_roundtrip_keeps_absolute_position_and_ring(tmp_path):
    from mlx_vlm.apc import _sequence_hash
    from mlx_vlm.models.cache import RotatingKVCache

    tokens = list(range(20))
    c = RotatingKVCache(max_size=8, keep=0)
    for i in tokens:
        c.update_and_fetch(mx.full((1, 2, 1, 4), i), mx.full((1, 2, 1, 4), i))
    template = [RotatingKVCache(max_size=8, keep=0)]
    assert c.offset == 20 and c.keys.shape[2] == 8
    assert check_loaded_cache(tokens, [c], template, kv_heads=2, head_dim=4)
    store = _store(tmp_path)
    key = _sequence_hash(tuple(tokens), 0, BLOCK)
    assert store.write_now(key, tokens, 0, [c], True)
    store.flush()
    _, _, loaded = store.load_exact_cache(key, prefix_len=20)
    assert loaded[0].meta_state == c.meta_state
    assert mx.array_equal(loaded[0].keys, c.keys).item()
    assert check_loaded_cache(tokens, loaded, template, kv_heads=2, head_dim=4)
    loaded[0]._idx = 9
    assert not check_loaded_cache(tokens, loaded, template)
    loaded[0]._idx = c._idx
    loaded[0].max_size = 9
    assert not check_loaded_cache(tokens, loaded, template)
    store.close()


def test_checkpoint_shorter_than_its_tokens_is_rejected():
    # A 32-token checkpoint whose attention layer only holds 16 positions would skip
    # 16 prompt tokens that were never prefilled.
    cache = _cache(n=32)
    assert check_loaded_cache(TOKENS, cache, None)
    cache[1].offset = 16
    assert not check_loaded_cache(TOKENS, cache, None)


def test_dropped_files_forget_their_token_tuples(tmp_path):
    # every written checkpoint keeps its full token tuple in RAM; budget eviction and
    # quarantine must drop it with the file, or a long-running server grows without bound
    store = _store(tmp_path)
    evicted = _put(store)
    assert evicted in store._tok_cache()
    assert store._evict_path(_path(store, evicted))
    assert evicted not in store._tok_cache()

    other = tuple(range(100, 132))
    bad = _put(store, other)
    assert bad in store._tok_cache()
    store.quarantine(_path(store, bad), "test")
    assert bad not in store._tok_cache()
    assert store._tok_cache() == {}


def test_exact_load_refreshes_mtime_for_the_budget_lru(tmp_path):
    """The root budget evicts by file mtime: a checkpoint that was just served must look recent."""
    store = _store(tmp_path)
    key = _put(store)
    path = _path(store, key)
    os.utime(path, (1_000_000, 1_000_000))
    assert _load(store, key) is not None
    assert path.stat().st_mtime > 1_000_000 + 3600


@pytest.mark.parametrize(
    "exc",
    [
        MemoryError(),
        OSError(12, "Cannot allocate memory"),
        OSError(4, "Interrupted system call"),
        RuntimeError("[metal::malloc] Unable to allocate 4096 bytes"),
        RuntimeError(
            "[METAL] Command buffer execution failed: Caused GPU Timeout Error"
        ),
    ],
)
def test_transient_load_errors_keep_the_file(tmp_path, monkeypatch, exc):
    store = _store(tmp_path)
    key = _put(store)
    path = _path(store, key)

    def boom(self, *a, **k):
        raise exc

    with monkeypatch.context() as mp:
        mp.setattr(SpillDiskStore.__mro__[1], "load_exact_cache", boom)
        assert _load(store, key) is None  # goes cold this time
    assert path.exists() and key in store._exact_index
    assert _load(store, key) is not None  # and serves once the pressure is gone


def test_corrupt_huge_dimension_header_is_quarantined_not_kept_as_transient(
    tmp_path, monkeypatch
):
    """MLX reports a bit-flipped huge dimension as an allocation failure; that is corruption."""
    import json
    import struct

    store = _store(tmp_path)
    key = _put(store)
    path = _path(store, key)
    raw = path.read_bytes()
    (hlen,) = struct.unpack("<Q", raw[:8])
    header = json.loads(raw[8 : 8 + hlen])
    name = next(n for n in header if n != "__metadata__")
    header[name]["shape"] = [1 << 40, *header[name]["shape"][1:]]
    new = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(new)) + new + raw[8 + hlen :])
    store._header_cache.clear()

    def malloc_fail(self, *a, **k):
        raise RuntimeError(
            "[metal::malloc] Attempting to allocate 4398046511104 bytes which is "
            "greater than the maximum allowed buffer size"
        )

    monkeypatch.setattr(SpillDiskStore.__mro__[1], "load_exact_cache", malloc_fail)
    assert _load(store, key) is None
    assert not path.exists()
    assert key not in store._exact_index
    assert store.invalidated == 1


def test_header_matching_payload_stays_transient(tmp_path):
    store = _store(tmp_path)
    key = _put(store)
    assert store._header_matches_payload(_path(store, key))


def test_lookup_does_not_reparse_stored_headers(tmp_path, monkeypatch):
    """Warm TTFT drifted up with every request because each lookup re-opened and re-parsed every stored shard header (upstream
    keeps 4): N repeats over M checkpoints must read each header at most once."""
    import mlx_vlm.apc as upstream

    store = _store(tmp_path)
    keys = []
    for i in range(12):
        keys.append(_put(store, tuple(range(1000 * i + 1, 1000 * i + 33))))
    store._header_cache.clear()
    reads = []
    real = upstream._read_safetensors_header
    monkeypatch.setattr(
        upstream, "_read_safetensors_header", lambda p: (reads.append(p), real(p))[1]
    )
    probe = tuple(range(5001, 5033)) + (7,)
    for _ in range(20):
        hit = store.find_exact_prefix(probe, extra_hash=0, block_size=BLOCK)
        assert hit is not None and hit[1] == 32
    assert len(reads) <= len(keys)
    # a dropped file is forgotten, not served
    store.drop_exact(hit[0])
    assert store.find_exact_prefix(probe, extra_hash=0, block_size=BLOCK) is None


def _dense(n, heads=2, dim=4):
    from mlx_vlm.models.cache import KVCache

    kv = KVCache()
    kv.keys = mx.ones((1, heads, n, dim), dtype=mx.bfloat16)
    kv.values = mx.ones((1, heads, n, dim), dtype=mx.bfloat16)
    kv.offset = n
    return [kv]


def _put_kind(store, tokens, extra, dense):
    from mlx_vlm.apc import _sequence_hash

    key = _sequence_hash(tuple(tokens), extra, BLOCK)
    assert store.write_now(
        key, tokens, extra, _dense(len(tokens)) if dense else _cache(len(tokens)), True
    )
    store.flush()
    return key


def test_find_exact_prefix_matches_upstream_on_random_stores(tmp_path):
    """The override must equal upstream DiskBlockStore.find_exact_prefix: return shape, longest wins, first-indexed wins a tie,
    trimmable (dense) checkpoints match whole blocks up to the first difference, min/max semantics, extra_hash, short stores."""
    import random

    from mlx_vlm.apc import DiskBlockStore

    rng = random.Random(21)
    hits = 0
    for trial in range(6):
        store = SpillDiskStore(tmp_path / f"t{trial}", namespace="ns", num_workers=1)
        base = [rng.randrange(1, 50) for _ in range(120)]
        for _ in range(14):
            n = rng.choice([3, 10, 15, 16, 17, 32, 48, 64, 100])
            toks = (
                base[:n]
                if rng.random() < 0.7
                else base[: rng.randrange(1, n)]
                + [rng.randrange(60, 90) for _ in range(n)][:n]
            )
            _put_kind(
                store, tuple(toks), rng.choice([0, 0, 7]), dense=rng.random() < 0.5
            )
        for _ in range(200):
            n = rng.choice([1, 5, 16, 17, 40, 65, 120])
            q = (
                base[:n]
                if rng.random() < 0.6
                else base[: rng.randrange(0, n)]
                + [rng.randrange(1, 90) for _ in range(n)][:n]
            )
            kw = {
                "extra_hash": rng.choice([0, 7, 9]),
                "max_prefix_tokens": rng.choice([None, 0, 8, 33, 70, 500]),
                "min_prefix_tokens": rng.choice([0, 0, 5, 16, 40]),
                "block_size": BLOCK,
            }
            want = DiskBlockStore.find_exact_prefix(store, tuple(q), **kw)
            got = store.find_exact_prefix(tuple(q), **kw)
            assert got == want, (q, kw, got, want)
            hits += got is not None
    assert hits > 100


def test_exact_meta_is_compact_shared_and_forgotten_on_eviction(tmp_path):
    store = _store(tmp_path)
    toks = tuple(range(1, 10001))
    key = _put(store, toks)
    store.find_exact_prefix(toks + (3,), extra_hash=0, block_size=BLOCK)
    meta = store._exact_meta_by_hash[key][1]
    assert meta[0].dtype.itemsize == 4 and meta[0].nbytes == 4 * len(toks)
    assert store.exact_meta_bytes() == 4 * len(
        toks
    )  # one array, shared with the token cache, not two
    store._evict_path(store._exact_index[key])
    assert key not in store._exact_meta_by_hash and key not in store._tok_cache()
    assert store.exact_meta_bytes() == 0


def test_stale_meta_rows_of_a_cleared_index_are_forgotten(tmp_path):
    store = _store(tmp_path)
    key = _put(store)
    store.find_exact_prefix(TOKENS + (3,), extra_hash=0, block_size=BLOCK)
    with store._index_lock:
        store._exact_index.clear()
    store.find_exact_prefix(TOKENS + (3,), extra_hash=0, block_size=BLOCK)
    assert key not in store._exact_meta_by_hash


def test_no_scan_when_the_caller_already_holds_the_longest_possible_prefix(
    tmp_path, monkeypatch
):
    store = _store(tmp_path)
    _put(store)
    monkeypatch.setattr(store, "_best_exact_prefix", lambda *a: pytest.fail("scanned"))
    assert (
        store.find_exact_prefix(
            TOKENS + (3,), extra_hash=0, min_prefix_tokens=len(TOKENS), block_size=BLOCK
        )
        is None
    )


def test_namespace_follows_expert_pruning(tmp_path, monkeypatch):
    """A cache written under lossy expert pruning must not be restored by an unpruned (or differently pruned) session."""
    from yunshu_engine.engine import Engine

    ckpt = tmp_path / "m"
    ckpt.mkdir()
    (ckpt / "config.json").write_text("{}")
    (ckpt / "tokenizer.json").write_text("{}")
    (ckpt / "model.safetensors").write_bytes(b"a" * 10)
    eng = Engine.__new__(Engine)
    eng._model_path = str(ckpt)
    monkeypatch.delenv("YUNSHU_ESTREAM_PRUNE_COVERAGE", raising=False)
    plain = eng._apc_disk_namespace()
    monkeypatch.setenv("YUNSHU_ESTREAM_PRUNE_COVERAGE", "0.95")
    p95 = eng._apc_disk_namespace()
    monkeypatch.setenv("YUNSHU_ESTREAM_PRUNE_COVERAGE", "0.97")
    p97 = eng._apc_disk_namespace()
    monkeypatch.setenv("YUNSHU_ESTREAM_PRUNE_MODE", "alias")
    alias97 = eng._apc_disk_namespace()
    monkeypatch.setenv("YUNSHU_ESTREAM_PRUNE_COVERAGE", "0")
    # off: the unpruned namespace is unchanged
    assert eng._apc_disk_namespace() == plain
    assert len({plain, p95, p97, alias97}) == 4
