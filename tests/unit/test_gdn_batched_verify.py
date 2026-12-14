"""SPEC-27 lever (d): the batched verify launch is the per-row verify kernel's arithmetic, row
for row — the wrapper only decomposes the grid's head axis into (batch row, head) and offsets
every per-row array by its stride; the state input is per-slot (state0..state15, piece 2), so a
committed state is never re-stacked. The CPU tests pin the dispatch contract (shape, the uniform
deferred-states decision, the canonical-state decline, the slot contract); the kernel identity
runs where Metal does (the M3 helper through m3run, like the other GDN kernel tests)."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen4.kernels import qwen4_gdn
from yunshu_engine.kernels.omlx_q4 import gdn_prework as prework

HK, HV, DK, DV = 2, 4, 128, 128
C = 2 * HK * DK + HV * DV  # the conv channels
P = C + HV * DV + 2 * HV  # the packed row: qkv | z | b | a


# ── dispatch contract (CPU) ─────────────────────────────────────────────────


def test_batched_verify_shape_pins_the_uniform_window_contract():
    assert qwen4_gdn._batched_verify_shape([(0, 2), (2, 4), (4, 6)]) == 2
    assert qwen4_gdn._batched_verify_shape([(0, 4), (4, 8)]) == 4
    assert qwen4_gdn._batched_verify_shape([(0, 2), (2, 3)]) is None  # mixed widths
    assert (
        qwen4_gdn._batched_verify_shape([(0, 1), (1, 2)]) is None
    )  # width 1 is the decode batch's
    assert qwen4_gdn._batched_verify_shape([(0, 2)]) == 2  # a lone row still shapes
    assert qwen4_gdn._batched_verify_shape([]) is None
    over = [(b * 2, (b + 1) * 2) for b in range(qwen4_gdn.MAX_BATCH_ROWS + 1)]
    assert qwen4_gdn._batched_verify_shape(over) is None
    at_cap = [(b * 2, (b + 1) * 2) for b in range(qwen4_gdn.MAX_BATCH_ROWS)]
    assert qwen4_gdn._batched_verify_shape(at_cap) == 2


def test_deferred_decision_is_uniform_or_none(monkeypatch):
    from yunshu_engine.kernels.omlx_q4 import gdn_verify_fused

    monkeypatch.setattr(prework, "_QWEN4_VERIFY_DEFERRED_STATES", True)
    monkeypatch.setattr(
        gdn_verify_fused,
        "deferred_states_ready",
        lambda cache, index, length: cache["ready"],
    )

    def caches(*flags):
        return [{"ready": f} for f in flags]

    assert (
        prework._qwen4_verify_deferred_uniform([], 1) is False
    )  # a width-1 window is not deferred
    assert prework._qwen4_verify_deferred_uniform(caches(True, True, True), 2) is True
    assert prework._qwen4_verify_deferred_uniform(caches(False, False), 2) is False
    assert prework._qwen4_verify_deferred_uniform(caches(True, False), 2) is None
    monkeypatch.setattr(prework, "_QWEN4_VERIFY_DEFERRED_STATES", False)
    assert prework._qwen4_verify_deferred_uniform(caches(True, True), 2) is False


def test_batched_verify_declines_a_noncanonical_state():
    # the kernel-side gate mirrors _batched_decode's: a conv slot that is not [1, 3, C] (or a
    # state that is not [1, hv, dv, dk] fp32) declines with None, and the caller falls back to
    # the per-row loop, which re-checks every row.
    plan = (None,) * 8 + (HK, HV, DK, DV)
    caches = [
        [
            mx.zeros((2, 3, C)),
            mx.zeros((1, HV, DV, DK)),
        ],  # conv slot wrong: two batch rows' worth
    ]
    assert (
        qwen4_gdn._batched_verify(None, None, plan, None, [(0, 2)], caches, 2, False)
        is None
    )
    caches = [
        [
            mx.zeros((1, 3, C)),
            mx.zeros((1, HV, DV, DK), dtype=mx.bfloat16),
        ],  # state dtype wrong
    ]
    assert (
        qwen4_gdn._batched_verify(None, None, plan, None, [(0, 2)], caches, 2, False)
        is None
    )


def test_the_fused_wrapper_pins_its_slot_contract():
    # piece 2 (SPEC-27 lever d): the state input is 16 named slots, one array per row. A slot
    # mismatch would silently read another row's state, so the wrapper fails closed on it (and on
    # a batch wider than the slots) before anything compiles.
    proj = mx.zeros((3, 2, P), dtype=mx.bfloat16)
    conv = mx.zeros((3, 3, C), dtype=mx.bfloat16)
    states = [mx.zeros((1, HV, DV, DK), dtype=mx.float32) for _ in range(3)]
    with pytest.raises(ValueError, match="state arrays"):
        prework.qwen4_batch_verify_step_fused(
            proj, conv, None, None, None, None, states[:2], None, None, HK, HV, DK, DV
        )
    with pytest.raises(ValueError, match="16 per-slot"):
        prework.qwen4_batch_verify_step_fused(
            mx.zeros((17, 2, P), dtype=mx.bfloat16),
            mx.zeros((17, 3, C), dtype=mx.bfloat16),
            None,
            None,
            None,
            None,
            [mx.zeros((1, HV, DV, DK), dtype=mx.float32) for _ in range(17)],
            None,
            None,
            HK,
            HV,
            DK,
            DV,
        )


def test_the_restack_gate_declines_on_measured_misses_and_resumes_on_hits():
    # The measured-shape gate (SPEC-27 lead review 12-14): the dispatch declines the batched
    # verify launch when the measured conv-stack miss rate says the re-stack costs more than the
    # launch saves. The gate reads the decaying miss rate fed by _stacked (tag "verify", slot 0)
    # — never the row count — and the fallback is the bit-identical per-row loop.
    saved = dict(qwen4_gdn._STATE)
    saved_stacks = dict(qwen4_gdn._STACKS)
    try:
        for k in list(qwen4_gdn._STATE):
            if k.startswith("stack_verify_s0") or k == "verify_restack_gate_declines":
                del qwen4_gdn._STATE[k]
        layer = SimpleNamespace()
        qwen4_gdn._STACKS.pop(id(layer), None)

        def miss_call():
            # a replaced entry: a fresh array every call, so the memo identity check never hits
            caches = [{0: mx.zeros((1, C))} for _ in range(2)]
            return qwen4_gdn._stacked(layer, 0, caches, "verify")

        for _ in range(qwen4_gdn.VERIFY_RESTACK_GATE_WARMUP - 1):
            miss_call()
        assert not qwen4_gdn._verify_restack_unprofitable()  # warmup: no decline yet
        miss_call()
        assert (
            qwen4_gdn._verify_restack_unprofitable()
        )  # structural misses: EMA at 1.0 -> decline
        # hits feed the EMA down: a steady hit rate re-enables the launch (adaptive both ways)
        stacked = mx.zeros((2, C))
        parts = [stacked[i : i + 1] for i in range(2)]
        qwen4_gdn._STACKS[id(layer)] = {0: (parts, stacked)}
        caches = [{0: p} for p in parts]
        for _ in range(200):
            assert qwen4_gdn._stacked(layer, 0, caches, "verify") is stacked
        assert not qwen4_gdn._verify_restack_unprofitable()
        # decode-tag stacks do not feed the gate
        calls_before = qwen4_gdn._STATE["stack_verify_s0_calls"]
        for _ in range(10):
            qwen4_gdn._stacked(layer, 0, caches, "decode")
        assert qwen4_gdn._STATE["stack_verify_s0_calls"] == calls_before
    finally:
        qwen4_gdn._STATE.clear()
        qwen4_gdn._STATE.update(saved)
        qwen4_gdn._STACKS.clear()
        qwen4_gdn._STACKS.update(saved_stacks)


def test_verify_dispatch_mode_reports_the_gates_current_path():
    # The round driver prices allocations from per-verify-path cost curves (SPEC-27 lead
    # review 12-15): the reader reports which dispatch path the gate runs NOW, so a declined
    # regime is priced from measured per-row steps and never from the batched curve's keys
    # (the served b_c4L: the batched warmup's key-10 price locked the per-row cell into
    # rotating 3-of-5-row picks — 1208 drafted vs 1428, wall 13.77 s vs 11.43 s).
    saved = dict(qwen4_gdn._STATE)
    try:
        for k in [k for k in qwen4_gdn._STATE if k.startswith("stack_verify_s0")]:
            del qwen4_gdn._STATE[k]
        # warmup: the gate may not decline yet — the fused launch runs
        assert qwen4_gdn.verify_dispatch_mode() == "batched"
        # past warmup on structural misses: declined — the per-row loop runs
        qwen4_gdn._STATE["stack_verify_s0_calls"] = qwen4_gdn.VERIFY_RESTACK_GATE_WARMUP
        qwen4_gdn._STATE["stack_verify_s0_ema"] = 0.9
        assert qwen4_gdn.verify_dispatch_mode() == "per_row"
        # hits pull the EMA down: re-enabled — adaptive both ways
        qwen4_gdn._STATE["stack_verify_s0_ema"] = 0.2
        assert qwen4_gdn.verify_dispatch_mode() == "batched"
    finally:
        qwen4_gdn._STATE.clear()
        qwen4_gdn._STATE.update(saved)


# ── kernel identity (Metal; runs on the M3 helper) ─────────────────────────


def _case(batch, steps, seed):
    mx.random.seed(seed)
    bf = mx.bfloat16
    proj = mx.random.normal((batch, steps, P)).astype(bf)
    conv_state = mx.random.normal((batch, 3, C)).astype(bf)
    state = (0.3 * mx.random.normal((batch, HV, DV, DK))).astype(mx.float32)
    weights = SimpleNamespace(
        conv_w=mx.random.normal((C, 4)).astype(bf),
        q_scale=mx.array(DK**-0.5, dtype=bf),
        A_log=mx.random.normal((HV,)).astype(bf),
        dt_bias=mx.random.normal((HV,)).astype(bf),
        norm_w=mx.random.normal((DV,)).astype(bf),
        eps=mx.array(1e-6, dtype=mx.float32),
    )
    return proj, conv_state, state, weights


def _run(fn, proj_b, conv_b, state_b, w, history):
    return fn(
        proj_b,
        conv_b,
        w.conv_w,
        w.q_scale,
        w.A_log,
        w.dt_bias,
        state_b,
        w.norm_w,
        w.eps,
        HK,
        HV,
        DK,
        DV,
        history,
    )


def _same_bitwise(a, b):
    return mx.array_equal(a.view(mx.uint8), b.view(mx.uint8)).item()


@pytest.mark.parametrize("steps", [2, 3, 4])
@pytest.mark.parametrize("history", [False, True])
def test_batched_verify_is_bit_identical_to_the_per_row_kernel(steps, history):
    if not mx.metal.is_available():
        pytest.skip("no Metal")
    batch = 4
    proj, conv_state, state, w = _case(batch, steps, seed=steps * 10 + history)
    hist = history and steps > 1
    batched = _run(
        prework.qwen4_batch_verify_step_fused,
        proj,
        conv_state,
        # piece 2 (SPEC-27 lever d): the state input is per-slot — one [1, hv, dv, dk] array per
        # row, the same slices the per-row reference below reads (slots past batch: wrapper dummies).
        [state[b : b + 1] for b in range(batch)],
        w,
        hist,
    )
    for b in range(batch):
        single = _run(
            prework.qwen4_verify_step_fused,
            proj[b : b + 1],
            conv_state[b : b + 1],
            state[b : b + 1],
            w,
            hist,
        )
        # (conv_out, window, states, state_out, out); states is None without history
        for i in (0, 1, 3, 4):
            assert _same_bitwise(batched[i][b : b + 1], single[i]), (i, b)
        if hist:
            assert _same_bitwise(batched[2][b : b + 1], single[2]), b
