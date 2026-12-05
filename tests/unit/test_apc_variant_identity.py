"""APC identity across variants and conversations (findings #243, #247).

#247: a checkpoint stored under one hidden / draft variant (a drafting row's cache carries the MTP head's KV after the
target layers; DFlash and the n-gram namespace have other layouts) is refused when restored into another: the
variant is part of the APC key (``RoundDriver.apc_salt``), so the other variant misses instead of restoring
a cache of the wrong layout.

#243: Flash-Next QSA checkpoints (K/V plus the indexer keys, positions and pooled block summaries) restored from
the SSD tier give back exactly the restored conversation's own arrays, whatever conversation was stored or restored
before it.
"""

from __future__ import annotations

import random
from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from mlx_vlm.apc import _sequence_hash  # noqa: E402
from mlx_vlm.models.cache import ArraysCache, KVCache  # noqa: E402

from tests.support.split_plans import NO_SPLIT  # noqa: E402
from yunshu_engine.apc_manager import YunshuAPCManager  # noqa: E402
from yunshu_engine.round_driver import driver as drv  # noqa: E402

BLOCK = 16


def _driver(dflash=None, suffix=""):
    return SimpleNamespace(
        dflash=dflash,
        head=None,
        plan=NO_SPLIT,
        layer=SimpleNamespace(apc_suffix=lambda: suffix),
    )


def _salt(d, extra, drafting, ngram=False):
    return drv.RoundDriver.apc_salt(d, extra, drafting, ngram)


def _cache(n: int, seed: int):
    mx.random.seed(seed)
    rec = ArraysCache(2)
    rec.cache = [mx.random.normal((1, 4, 8)), mx.random.normal((1, 2, 3))]
    kv = KVCache()
    kv.update_and_fetch(
        mx.random.normal((1, 2, n, 8)).astype(mx.bfloat16),
        mx.random.normal((1, 2, n, 8)).astype(mx.bfloat16),
    )
    mx.eval(rec.cache, kv.keys, kv.values)
    return [rec, kv]


def _toks(n, seed):
    r = random.Random(seed)
    return [r.randrange(3, 800) for _ in range(n)]


def test_hidden_variants_have_distinct_apc_keys():
    d = _driver()
    plain, drafting = _salt(d, 7, False), _salt(d, 7, True)
    assert plain != drafting  # an MTP-head row's layout is not a plain row's
    assert _salt(d, 7, False, ngram=True) not in (plain, drafting)
    assert (
        _salt(d, 8, False) != plain
    )  # the request's own extra hash (media, adapter) still separates
    # a DFlash driver keeps no head KV in the target cache: one namespace whatever the row drafts
    df = _driver(dflash=object())
    assert _salt(df, 7, True) == _salt(df, 7, False)
    # the layer's own arithmetic key separates layers
    assert _salt(_driver(suffix=":x"), 7, False) != plain


def test_a_checkpoint_stored_under_one_variant_is_refused_by_another():
    d = _driver()
    plain, drafting = _salt(d, 0, False), _salt(d, 0, True)
    m = YunshuAPCManager(num_blocks=8, block_size=BLOCK, overrides={"memory_max_gb": 1})
    ids = _toks(96, 1)
    m.begin_request()
    assert m.store_exact_cache(ids, _cache(96, 1), extra_hash=drafting)
    probe = ids + [5, 6]
    _, n_same = m.lookup_exact_cache(probe, extra_hash=drafting)
    assert n_same == 96
    cache, n_other = m.lookup_exact_cache(probe, extra_hash=plain)
    assert n_other == 0 and not cache


def _qsa_cache(n: int, seed: int):
    """A Flash-Next layer cache with every QSA field filled from ``seed`` (a conversation's own values)."""
    language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    mx.random.seed(seed)
    c = language.QSAKVCache()
    c.update_and_fetch(
        mx.random.normal((1, 2, n, 8)).astype(mx.bfloat16),
        mx.random.normal((1, 2, n, 8)).astype(mx.bfloat16),
    )
    c.index_keys = mx.random.normal((1, n, 2, 8)).astype(mx.bfloat16)
    c.index_position_ids = mx.broadcast_to(mx.arange(n)[None], (1, n)) + 0
    c.index_block_keys = mx.random.normal((1, n // 4, 2, 8)).astype(mx.bfloat16)
    c.index_block_ratio = 4
    mx.eval(c.keys, c.values, c.index_keys, c.index_position_ids, c.index_block_keys)
    return c


def _state(c):
    st = c.state
    return [
        a
        for a in (st if isinstance(st, (list, tuple)) else [st])
        if hasattr(a, "shape")
    ]


def test_qsa_checkpoints_restore_their_own_blocks_after_another_conversation(tmp_path):
    import time

    from yunshu_engine.apc_storage import DeviceProfile, TieredDiskStore

    n = 128
    disk = TieredDiskStore(
        tmp_path / "t0", namespace="ns", num_workers=1, max_bytes=1 << 30
    )
    disk.profile = DeviceProfile("/x", 8e9, 8e9, 0.0001, time.time())
    disk.prefill_tps = 700.0
    a, b = _toks(n, 11), _toks(n, 12)
    ca, cb = [_qsa_cache(n, 1)], [_qsa_cache(n, 2)]
    for toks, cache in ((a, ca), (b, cb)):
        key = _sequence_hash(tuple(toks), 0, BLOCK)
        assert disk.write_now(key, toks, 0, cache, True)
    disk.flush()
    for toks, want in ((b, cb), (a, ca), (b, cb)):  # B after A, A after B, B again
        hit = disk.find_exact_prefix(toks + [5], extra_hash=0, block_size=BLOCK)
        assert hit is not None and hit[1] == n
        loaded = disk.load_exact_cache(hit[0], prefix_len=n)
        assert loaded is not None
        got = loaded[2]
        assert len(got) == 1
        for x, y in zip(_state(got[0]), _state(want[0]), strict=True):
            assert x.shape == y.shape and mx.array_equal(x, y).item()
        assert got[0].index_block_ratio == 4
