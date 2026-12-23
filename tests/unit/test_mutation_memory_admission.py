"""Mutation-survivor kills for the host admission arithmetic and the KV / prefill estimator (MUTATION_1126).

Pure arithmetic with injected host readings: every boundary is hit exactly (the equal case and one byte either side).
"""

from __future__ import annotations

from yunshu_engine import memory_admission as ma

GIB = ma.GIB
MARGIN = ma.ESTIMATE_MARGIN


def _eff(estimate: int) -> int:
    return int(estimate * (1 + MARGIN))


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def _adm(
    host,
    *,
    reserve=0,
    reclaim=0,
    ceiling=None,
    apc=0,
    held=0,
    clock=None,
    ttl=0.5,
    reads=None,
):
    def read():
        if reads is not None:
            reads.append(1)
        return host() if callable(host) else host

    a = ma.HostAdmission(
        reserve_bytes=reserve,
        reclaimable=lambda: reclaim,
        ceiling_free=lambda: ceiling,
        read=read,
        ttl_s=ttl,
        clock=clock or _Clock(),
    )
    a.apc_resident = lambda: apc
    a.held_release = lambda: held
    return a


def _host(available, swap=0, level=ma.LEVEL_NORMAL):
    return ma.HostMemory(
        total=64 * GIB, available=available, swap_used=swap, level=level
    )


# ---------------------------------------------------------------- decide


def test_hold_boundary_is_exactly_the_reserve_with_the_margin_applied():
    est, reserve = 3 * GIB, 2 * GIB
    edge = _eff(est) + reserve  # live - estimate == reserve: admitted
    assert _adm(_host(edge), reserve=reserve).decide(est, 0, True).admit is True
    held = _adm(_host(edge - 1), reserve=reserve).decide(est, 0, True)
    assert held.admit is False and held.reason == "memory" and not held.refuse


def test_committed_growth_of_running_requests_is_subtracted():
    a = _adm(_host(10 * GIB), reserve=0)
    assert a.decide(2 * GIB, 0, True).admit is True
    assert a.decide(2 * GIB, 9 * GIB, True).admit is False


def test_refusal_boundary_and_only_when_idle():
    est = 5 * GIB
    hard = _eff(est)
    a = _adm(_host(64 * GIB), ceiling=hard)
    assert a.decide(est, 0, False).admit is True  # equal: fits
    a = _adm(_host(64 * GIB), ceiling=hard - 1)
    refused = a.decide(est, 0, False)
    assert (
        refused.refuse is True
        and refused.reason == "memory_limit"
        and refused.limit_bytes == hard - 1
    )
    # something running: held at most, never refused
    busy = _adm(_host(64 * GIB), ceiling=hard - 1).decide(est, 0, True)
    assert busy.refuse is False


def test_critical_pressure_holds_and_warn_does_not():
    assert (
        _adm(_host(60 * GIB, level=ma.LEVEL_CRITICAL)).decide(GIB, 0, True).admit
        is False
    )
    assert _adm(_host(60 * GIB, level=ma.LEVEL_WARN)).decide(GIB, 0, True).admit is True


def test_swap_growth_boundary_is_strictly_above_the_floor():
    swap = [100]
    clock = _Clock()
    a = _adm(lambda: _host(60 * GIB, swap=swap[0]), clock=clock)
    assert a.decide(GIB, 0, True).admit is True  # floor = 100
    clock.now += 1
    swap[0] = 100 + ma.SWAP_GROWTH_BYTES
    assert a.decide(GIB, 0, True).admit is True  # equal to the allowed growth
    clock.now += 1
    swap[0] = 100 + ma.SWAP_GROWTH_BYTES + 1
    assert a.decide(GIB, 0, True).admit is False


def test_swap_floor_follows_the_lowest_reading():
    swap = [100]
    clock = _Clock()
    a = _adm(lambda: _host(60 * GIB, swap=swap[0]), clock=clock)
    a.decide(GIB, 0, True)
    clock.now += 1
    swap[0] = 50
    a.decide(GIB, 0, True)  # floor drops to 50
    clock.now += 1
    swap[0] = 50 + ma.SWAP_GROWTH_BYTES + 1
    assert a.decide(GIB, 0, True).admit is False


def test_host_reading_is_cached_for_the_ttl_then_refreshed():
    reads: list = []
    clock = _Clock()
    a = _adm(_host(GIB), clock=clock, ttl=0.5, reads=reads)
    a.host()
    a.host()
    assert len(reads) == 1
    clock.now += 0.6
    a.host()
    assert len(reads) == 2


def test_hold_is_counted():
    a = _adm(_host(GIB), reserve=GIB)
    assert a.decide(GIB, 0, True).admit is False
    assert a.hold_checks == 1


# ---------------------------------------------------------------- room


def test_hard_free_counts_apc_entries_and_the_held_reply_cache():
    a = _adm(_host(GIB), ceiling=1 * GIB, apc=2 * GIB, held=3 * GIB)
    assert a.hard_free() == 6 * GIB
    assert _adm(_host(GIB), ceiling=None).hard_free() is None


def test_available_is_the_smaller_bound_and_adds_reclaimable_buffers():
    assert (
        _adm(_host(10 * GIB), reclaim=2 * GIB, ceiling=4 * GIB).available() == 4 * GIB
    )
    assert _adm(_host(3 * GIB), reclaim=2 * GIB, ceiling=9 * GIB).available() == 5 * GIB


def test_needs_held_release_includes_the_equal_case_and_excludes_a_fit_without_it():
    est = 4 * GIB
    need = _eff(est)
    # hard = need: fits only with the held bytes
    a = _adm(_host(GIB), ceiling=need - 2 * GIB, apc=0, held=2 * GIB)
    assert a.needs_held_release(est) is True
    a = _adm(_host(GIB), ceiling=need, held=2 * GIB)  # fits without the release
    assert a.needs_held_release(est) is False


def test_pressure_shortfall_is_the_real_deficit_at_every_level():
    base = dict(reserve=8 * GIB)
    assert _adm(_host(60 * GIB, level=ma.LEVEL_WARN), **base).pressure_shortfall() == 0
    assert (  # short under kernel pressure: what the caches could still give does not count
        _adm(
            _host(5 * GIB, level=ma.LEVEL_WARN), reclaim=2 * GIB, **base
        ).pressure_shortfall()
        == 3 * GIB
    )
    assert (
        _adm(_host(60 * GIB, level=ma.LEVEL_NORMAL), **base).pressure_shortfall() == 0
    )
    assert (
        _adm(_host(5 * GIB, level=ma.LEVEL_NORMAL), **base).pressure_shortfall()
        == 3 * GIB
    )


# ---------------------------------------------------------------- KV sizing


def test_kv_bytes_per_token_skips_shared_layers_and_counts_k_and_v():
    cfg = {
        "num_hidden_layers": 8,
        "layer_types": [
            "full",
            "linear",
            "full",
            "linear",
            "full",
            "linear",
            "full",
            "full",
        ],
        # the last two reuse earlier KV: only the first six own theirs
        "num_kv_shared_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
    }
    assert ma.kv_bytes_per_token(cfg) == 2 * 2 * 3 * 2 * 8
    cfg["num_kv_shared_layers"] = 0
    assert ma.kv_bytes_per_token(cfg) == 2 * 2 * 5 * 2 * 8


def test_kv_bytes_per_token_full_attention_interval_counts_own_layers_only():
    cfg = {
        "num_hidden_layers": 8,
        "full_attention_interval": 4,
        "num_attention_heads": 2,
        "head_dim": 4,
        "num_kv_shared_layers": 2,
    }
    assert ma.kv_bytes_per_token(cfg) == 2 * 2 * (6 // 4) * 2 * 4
    cfg["num_kv_shared_layers"] = 0
    assert ma.kv_bytes_per_token(cfg) == 2 * 2 * (8 // 4) * 2 * 4


# ---------------------------------------------------------------- estimator


def _gate(**kw):
    base = dict(kv_per_token=100, act_per_token=240)
    base.update(kw)
    return ma.MemoryGate(**base)


def test_estimate_is_kv_of_prompt_and_output_plus_the_uncached_chunk_workspace():
    g = _gate(attn_heads=2)
    p, m = 1000, 50
    full = (
        (p + m) * 100
        + min(p, ma.PREFILL_STEP) * 240
        + min(p, ma.PREFILL_STEP) * p * 2 * 2
    )
    assert g.estimate(p, m) == full
    # 900 cached tokens: one 100-token chunk remains
    cached = (p + m) * 100 + 100 * 240 + 100 * p * 2 * 2
    assert g.estimate(p, m, cached_tokens=900) == cached


def test_estimate_adds_flush_draft_head_and_expansion_terms():
    g = _gate(act_per_token=0, expand_per_token=3)
    g.flush_per_token, g.draft_kv_per_token, g.head_bytes = 5, 7, 11
    p = 500
    assert g.estimate(p, 0) == p * 100 + p * 3 + p * 5 + p * 7 + 11


def test_snapshot_bytes_hold_at_most_ckpt_spans_checkpoints():
    g = _gate()
    g.ckpt_spans, g.ckpt_grid, g.ckpt_per_token, g.ckpt_fixed = 2, 1000, 1, 0
    assert g.snapshot_bytes(5000) == 2 * 5000
    assert g.snapshot_bytes(1500) == 1 * 1500


def test_retained_bytes_kept_when_the_room_equals_the_need():
    g = _gate(act_per_token=0, ceiling_free=lambda: 11000, read=lambda: _host(GIB))
    g.retained_per_token, g.prefill_span = 10, 100
    assert g.retained_bytes(1000) == 10000  # need = 10000 + 100 * 10 == room: kept
    g2 = _gate(act_per_token=0, ceiling_free=lambda: 10999, read=lambda: _host(GIB))
    g2.retained_per_token, g2.prefill_span = 10, 100
    assert g2.retained_bytes(1000) == 100 * 10  # one span only


def test_measured_workspace_scales_with_the_chunk():
    g = _gate(workspace=(ma.PREFILL_STEP * 10, 0))
    assert g.chunk_workspace(ma.PREFILL_STEP // 2, 0) == ma.PREFILL_STEP * 10 // 2
    assert g.chunk_workspace(ma.PREFILL_STEP, 0) == ma.PREFILL_STEP * 10


def test_prompt_inputs_exist_only_with_a_measured_workspace():
    assert _gate().prompt_inputs(100) == 0
    assert _gate(workspace=(0, 0)).prompt_inputs(100) == 100 * (240 // ma.ACT_EXPANSION)


def test_apc_reserve_for_a_store_excludes_the_checkpoints_own_kv():
    g = _gate(workspace=(0, 0), expand_per_token=3)
    c = 4000
    assert g.apc_reserve_bytes(c, storing=True) == c * 3 + c * (240 // ma.ACT_EXPANSION)
    assert g.apc_reserve_bytes(c, storing=False) == c * (240 // ma.ACT_EXPANSION)
    assert _gate().apc_reserve_bytes(c) is None


def test_max_prompt_tokens_is_the_longest_prompt_that_fits():
    g = _gate(act_per_token=0)
    m = 10

    def need(t):
        return int(g.estimate(t, m) * (1 + MARGIN))

    limit = need(700)
    best = max(t for t in range(0, 1000) if need(t) <= limit)
    assert g.max_prompt_tokens(1000, m, limit) == best == 700
    assert g.max_prompt_tokens(1000, m, limit - 1) == 699


def test_old_swap_growth_stops_holding_after_the_window():
    """An old swap burst that stopped no longer holds concurrent requests (macOS rarely shrinks swap)."""
    swap = [100]
    clock = _Clock()
    a = _adm(lambda: _host(60 * GIB, swap=swap[0]), clock=clock)
    a.decide(GIB, 0, True)  # floor = 100
    clock.now += 1
    swap[0] = 100 + ma.SWAP_GROWTH_BYTES + 1
    assert a.decide(GIB, 0, True).admit is False  # swapping now
    clock.now += ma.SWAP_WINDOW_S + 1
    assert a.decide(GIB, 0, True).admit is True  # flat for a whole window: not swapping
    clock.now += 1
    swap[0] += ma.SWAP_GROWTH_BYTES + 1
    assert a.decide(GIB, 0, True).admit is False  # a new burst holds again
