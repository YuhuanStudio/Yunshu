"""Host-tax slimming of the Qwen4 decode path (item-3 attempt 1): the per-call telemetry sites use
engagement's unlocked cell pattern (snapshot semantics identical to count(): same {count, last_ms}
shape, same reset/untraced treatment), and the lazy module accessors resolve to the real modules
once. Nothing here changes arithmetic. (A third candidate -- caching _row_ok's per-call geometry
reads through cached_per_module -- was measured and reverted before landing: the children-identity
validation costs more than the reads it saves; see rsi/results/gap9-microbench.json.)"""

from yunshu_engine import engagement


def test_segment_telemetry_cells_are_the_cheap_pattern():
    from yunshu_engine.arch.qwen4 import flashnext

    assert flashnext._HC_CELL is engagement.cheap("qwen4_omlx_hc")
    assert flashnext._MOE_CELL is engagement.cheap("qwen4_omlx_moe")
    assert flashnext._MOE_WINDOW_CELL is engagement.cheap("qwen4_omlx_moe_window")
    engagement.reset()
    flashnext._HC_CELL[0] += 1
    flashnext._MOE_WINDOW_CELL[0] += 2
    snap = engagement.snapshot()
    assert snap["qwen4_omlx_hc"] == {"count": 1, "last_ms": None}
    assert snap["qwen4_omlx_moe_window"] == {"count": 2, "last_ms": None}
    engagement.reset()
    assert "qwen4_omlx_hc" not in engagement.snapshot()


def test_gdn_fused_cell_counts_without_the_lock():
    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward

    assert tf_hc_forward._GDN_FUSED_CELL is engagement.cheap("qwen4_gdn_fused")
    engagement.reset()
    tf_hc_forward._GDN_FUSED_CELL[0] += 3
    assert engagement.snapshot()["qwen4_gdn_fused"]["count"] == 3
    engagement.reset()


def test_lazy_accessors_resolve_to_the_real_modules():
    from yunshu_engine.arch.qwen4 import flashnext
    from yunshu_engine.arch.qwen4.kernels import omlx_decode, qwen4_gdn
    from yunshu_engine.kernels.omlx_q4 import gdn_prework

    assert qwen4_gdn._prework() is gdn_prework
    assert qwen4_gdn._prework() is gdn_prework  # stable across calls
    assert flashnext._omlx() is omlx_decode
