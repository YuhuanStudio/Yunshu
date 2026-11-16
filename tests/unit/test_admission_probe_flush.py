"""Admission: the prefix-cache flush is part of the estimate, and the packed layers' probe grows caches to depth."""

import pytest

from yunshu_engine.memory_admission import MemoryGate

mx = pytest.importorskip("mlx.core")


def _gate(**kw):
    return MemoryGate(
        kv_per_token=64 << 10,
        act_per_token=0,
        workspace=(1 << 30, 0),
        read=lambda: None,
        **kw,
    )


def test_flush_adds_to_the_estimate_but_not_to_the_apc_store_reserve():
    g = _gate()
    base = g.estimate(50_000, 32)
    store = g.apc_reserve_bytes(50_000)
    g.flush_per_token = int(g.kv_per_token * 1.15)
    assert g.estimate(50_000, 32) - base == 50_000 * g.flush_per_token
    assert (
        g.apc_reserve_bytes(50_000) == store
    )  # the next turn's room is unchanged by the flush term


def test_extend_grows_kv_and_qsa_caches_without_prefill():
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.round_driver.probe import _bytes, _extend

    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 2, 8, 4)), mx.ones((1, 2, 8, 4)))
    assert _extend([kv], 24) and kv.offset == 32
    assert kv.keys.shape[-2] >= 32 and _bytes([kv]) > 0
    language = pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
    q = language.QSAKVCache()
    q.update_and_fetch(mx.ones((1, 2, 8, 4)), mx.ones((1, 2, 8, 4)))
    q.update_indexer(mx.ones((1, 8, 2, 4)), mx.arange(8)[None] + 0)
    assert _extend([q], 24) and q.offset == 32
    assert q.index_keys.shape[1] == 32 and q.index_position_ids.shape[-1] == 32
