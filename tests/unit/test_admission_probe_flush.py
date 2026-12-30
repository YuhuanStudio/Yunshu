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
    q.update_indexer(mx.ones((1, 8, 4)), mx.arange(8)[None])
    assert _extend([q], 24) and q.offset == 32
    assert q.index_keys.shape[1] == 32 and q.index_position_ids.shape[-1] == 32


def test_flush_factor_covers_the_ladder_peak_with_the_checkpoint_below_the_final_kept():
    """Qwen3.8-27B memory_ladder (64 KiB KV per token) measured 14.70 GiB at 32K and 26.40 GiB at 64K with the interval
    checkpoint kept; the estimate without the flush term was 13.46 - 1.15 x 2 GiB and 25.34 - 1.15 x 4 GiB. The ladder
    fails an estimate short by more than max(5 percent, 0.5 GiB)."""
    from yunshu_engine.memory_admission import APC_FLUSH_KV_FACTOR

    gib = 1 << 30
    kv = 64 << 10
    for tokens, base_gib, measured in (
        (32768, 13.46 - 1.15 * 2, 14.70),
        (65536, 25.34 - 1.15 * 4, 26.40),
    ):
        est = base_gib + APC_FLUSH_KV_FACTOR * kv * tokens / gib
        assert measured - est <= max(est * 0.05, 0.5), (tokens, est)


def test_packed_probe_keeps_fixed_state_and_the_gate_charges_it(monkeypatch):
    from types import SimpleNamespace

    from yunshu_engine.memory_admission import build_gate
    from yunshu_engine.round_driver import probe

    fixed, per_token = 1 << 20, 64
    monkeypatch.setattr(probe, "_span", lambda *a, **k: None)
    monkeypatch.setattr(probe, "_probe_vocab", lambda lm: 100)
    sizes = iter([fixed + 256 * per_token, fixed + 512 * per_token])
    monkeypatch.setattr(probe, "_bytes", lambda cache: next(sizes))
    layer = SimpleNamespace(lm=None, new_cache=lambda: [])
    measured = probe.measure_cache_cost(layer, 256, 16384, 2048)
    assert measured == (per_token, 0, 0) and measured.fixed == fixed
    gate = build_gate(
        {},
        total_bytes=16 << 30,
        ceiling_gb=None,
        reserve_gb=None,
        measured=measured,
        workspace=(1000, 0),
    )
    assert gate.cache_fixed == fixed
    charged = gate.estimate(32, 8)
    store = gate.apc_reserve_bytes(32)
    gate.cache_fixed = 0
    assert charged - gate.estimate(32, 8) == fixed
    # The checkpoint already holds its fixed state; the next turn must not reserve it twice.
    assert store == gate.apc_reserve_bytes(32)
