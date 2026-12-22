"""Qwen4 (Flash-Next) Gated DeltaNet layer on oMLX's fused verify plan and deferred rollback.

One call replaces the upstream layer's chain of per-op kernels (stacked in-projection, conv + SiLU, L2
q/k normalization, gates, delta-rule recurrence, gated norm, out-projection) by the oMLX plan: row-exact
unrolled projection tiles around one fused step kernel.  For a speculative window the per-step recurrent
states are not written (``record_deferred_states``): a partial accept recomputes only the kept prefix,
instead of every round writing S-1 FP32 state histories.  A single decode row takes the same plan, so a
window row and the serial row are computed by the same arithmetic.

Anything the plan does not admit (other geometry or bits, padded or batched cache, masks, fp32 inputs, more
than 16 rows) falls back to the caller's original layer.
2-bit packs (TensorFold 2bit) are such a case: the plan has no 2-bit tiles, so those layers keep the
composed upstream layer (identity-checked against it).
"""

from __future__ import annotations

import functools
import logging
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import module_cache

logger = logging.getLogger(__name__)

MAX_ROWS = 8
_STATE: dict[str, Any] = {"engaged": 0, "fallback": 0, "packed": 0}

_PREWORK: Any = None


def _prework():
    """gdn_prework resolved once (a fixed module -- NOT a runtime variant like row_exact_qmv, whose
    per-call import stays): the import fired 3-4x per layer per step (~30 layers); first-use
    loading is unchanged."""
    global _PREWORK
    if _PREWORK is None:
        from yunshu_engine.kernels.omlx_q4 import gdn_prework as _m

        _PREWORK = _m
    return _PREWORK


def counters() -> dict[str, int]:
    return dict(_STATE)


def _split_in_rows(prework: Any, projections: Any) -> Any:
    """In-projection callable for layers whose four projections differ in bits or group size.

    Each projection runs its own row-exact unrolled tile (the arithmetic upstream's four separate one-row
    quantized matmuls use when they cannot be fused), and the outputs are concatenated into the layout the
    fused step kernel reads."""
    callables = []
    for linear in projections:
        call = prework.rows_qmv(
            linear.weight,
            linear.scales,
            linear.biases,
            linear.bits,
            linear.group_size,
            linear.mode,
            mx.bfloat16,
            prework._qwen4_verify_in_tile,
            unrolled=True,
        )
        if call is None:
            return None
        callables.append(call)

    def in_rows(x: Any) -> Any:
        return mx.concatenate([c(x) for c in callables], axis=-1)

    return in_rows


def _build_plan(module: Any) -> Any:
    prework = _prework()

    plan = prework._build_qwen4_verify_plan(module)
    if plan is not None:
        return plan
    if not prework._qwen4_gdn_geometry_ok(module):
        return None
    projections = (
        module.in_proj_qkv,
        module.in_proj_z,
        module.in_proj_b,
        module.in_proj_a,
    )
    # the layer's own geometry (preview 16 / 48 / 128, official release 16 / 32 / 128)
    dims = prework._gdn_dims(module)
    if dims is None:
        return None
    nk, nv, dk, hidden = dims.hk, dims.hv, dims.dk, dims.hidden
    sizes = (2 * nk * dk + nv * dk, nv * dk, nv, nv)
    out = module.out_proj
    if not (
        all(
            prework._canonical_projection(lin, n, None, in_dim=hidden)
            for lin, n in zip(projections, sizes, strict=True)
        )
        and prework._canonical_projection(out, hidden, None, in_dim=nv * dk)
    ):
        return None
    in_rows = _split_in_rows(prework, projections)
    out_rows = prework.rows_qmv(
        out.weight,
        out.scales,
        out.biases,
        out.bits,
        out.group_size,
        out.mode,
        mx.bfloat16,
        prework._qwen4_verify_out_tile,
        unrolled=True,
    )
    if in_rows is None or out_rows is None:
        return None
    return (
        in_rows,
        out_rows,
        module.conv1d.weight,
        mx.array(module.head_k_dim**-0.5, dtype=mx.bfloat16),
        module.A_log,
        module.dt_bias,
        module.norm.weight,
        mx.array(module.norm.eps, dtype=mx.float32),
        module.num_k_heads,
        module.num_v_heads,
        module.head_k_dim,
        module.head_v_dim,
    )


def plan_for(layer: Any) -> Any:
    """Cached verify plan of one GDN layer (uniform-format layers use oMLX's stacked plan)."""
    prework = _prework()

    if not prework._is_qwen4_gdn(layer):
        return None
    return prework.cached_per_module(layer, "_yunshu_qwen4_gdn_plan", _build_plan)


def gated_delta(
    verifier: Any, layer: Any, inputs: Any, mask: Any, cache: Any, original: Any
) -> Any:
    prework = _prework()

    length = int(inputs.shape[1]) if getattr(inputs, "ndim", 0) == 3 else 0
    row_ok = _row_ok(layer, inputs, mask, cache)
    plan = plan_for(layer) if row_ok else None
    if row_ok:
        if plan is not None:
            result = prework._qwen4_verify(plan, inputs, cache)
            if hasattr(cache, "advance"):
                cache.advance(length)
                verifier._helpers()._qwen3_5_advance_lengths_info(cache, length)
            _STATE["engaged"] += 1
            if _STATE["engaged"] == 1:
                logger.info("Qwen4 fused GDN verify engaged (%d rows)", length)
            return result
    _STATE["fallback"] += 1
    if mask is None:  # a masked verify is the composed layer by design
        from yunshu_engine import fallbacks

        fallbacks.record(
            "qwen4_gdn_verify",
            lambda: (
                f"rows={length} cache={type(cache).__name__} lengths={getattr(cache, 'lengths', None) is not None} "
                f"row_ok={row_ok} plan={'built' if plan is not None else 'none (geometry or projection layout not canonical)' if row_ok else 'not built'}: composed layer"
            ),
        )
    if _STATE["fallback"] == 1:
        logger.info(
            "Qwen4 fused GDN verify: first fallback to the composed layer (%d rows, mask %s)",
            length,
            mask is not None,
        )
    return original(verifier, layer, inputs, mask, cache)


def _row_ok(layer: Any, inputs: Any, mask: Any, cache: Any) -> bool:
    """The window of one row may take the fused verify plan (``gated_delta``'s gate); per call: it reads the row count, mask and cache state."""
    prework = _prework()

    length = int(inputs.shape[1]) if getattr(inputs, "ndim", 0) == 3 else 0
    dims = prework._gdn_dims(layer)
    return (
        dims is not None
        and mask is None
        and cache is not None
        and getattr(cache, "lengths", None) is None
        and 1 <= length <= MAX_ROWS
        and prework._qwen4_verify_state_eligible(inputs, cache, dims)
    )


# The batched one-token DECODE launch's row cap (SPEC-45 L047; omlx 5bd00e7f raised theirs
# 16 -> 64 with rows-equality tests at 24/32/64 on Metal). _batched_decode stacks the rows'
# conv windows and recurrent states as [B, ...] arrays and the kernel is row-count agnostic
# (per-row arithmetic — bit-identical to each row decoded alone), so a concurrent decode batch
# past 16 rows stays one fused launch per layer instead of falling to the per-row loop. The
# VERIFY cap below stays 16: its kernel takes the rows' states as fixed per-slot inputs
# (state0..state15), and the driver's fused packs cap verify at PACK_ROWS=16 positions anyway
# (flashnext.py:91).
MAX_DECODE_BATCH_ROWS = 64

MAX_BATCH_ROWS = 16
# SPEC-27 lever (d) dispatch gate. The batched verify launch is bit-identical to the per-row
# kernel (M3 identity test, m3-gdn-lever-d.log) and the rows-test equality block confirms the
# dispatch produces solo-identical cache state (m3-rows-contract-fix.log). Piece 1 paid a
# stacked-state memo miss on ~99.3% of verify rounds (window 53's served counters:
# stack_verify_s1_miss 30810 vs hit 210): every verify round re-concatenated the rows' states,
# 2 MB per row at the checkpoint's dims x 30 GDN layers, and the served cost was measured
# (window 52 bench c4 -2 to -3.5%; window 53 probe a_c2 -2.7% / a_c4 -4.0%), so d84c170f1 gated
# the dispatch off. Piece 2 removes the cost: the kernel's state input is per-slot
# (state0..state15, one [1, hv, dv, dk] array per row), so a commit that replaced a row's state
# is passed as-is — no re-stack, and slot 1 is no longer read through the memo at all (the
# memo[1] write stays for the decode chain). The gate is re-enabled; the served A/B (bench +
# probe cells, both arms) is the measurement that decides whether the launch stays on.
# The 12-14 bisect (window 80, job 1214-200423) is that measurement and it decided NO at c4:
# the residual cost is the slot-0 conv re-stack (99.6% verify-round memo misses — a commit
# replaces a row's conv array, so the memo identity check can never hit), and d-off recovered
# the whole baseline gap (nod +3.42% vs cand). The dispatch therefore carries the measured-shape
# gate below: the launch stays on only while the measured conv-stack miss rate says it pays for
# itself, and declines to the bit-identical per-row loop when it does not.
VERIFY_BATCH_DISPATCH = True
# measured-shape gate constants (SPEC-27 lead review 12-14): the EMA window, the decline
# threshold and the warmup (verify-s0 conv-stack calls before the gate may decline).
VERIFY_RESTACK_EMA_ALPHA = 1.0 / 64.0
VERIFY_RESTACK_EMA_DECLINE = 0.5
VERIFY_RESTACK_GATE_WARMUP = 64


def _verify_restack_unprofitable() -> bool:
    """True when the measured conv-stack miss rate says the batched verify launch's re-stack costs
    more than its launch saving, so the dispatch declines it to the per-row loop.

    The gate reads measured engagement — the decaying miss rate (EMA over the most recent ~64
    conv-stack calls, fed by ``_stacked`` for tag "verify" slot 0) — never the row count, so there
    is no row-count fork. The fallback is output-neutral: the batched kernel is bit-identical to
    the per-row one (test_batched_verify_is_bit_identical_to_the_per_row_kernel), and the decline
    counter (``verify_restack_gate_declines``) makes engagement observable. Adaptive both ways: a
    kernel fix that makes the memo hit pulls the EMA below the threshold and re-enables the launch
    without a redeploy of the decision."""
    if _STATE.get("stack_verify_s0_calls", 0) < VERIFY_RESTACK_GATE_WARMUP:
        return False
    return bool(_STATE.get("stack_verify_s0_ema", 1.0) > VERIFY_RESTACK_EMA_DECLINE)


def verify_dispatch_mode() -> str:
    """The verify dispatch path the measured-shape gate runs now: ``"batched"`` while the fused
    launch is admitted, ``"per_row"`` while it declines (or the dispatch is off).

    The round driver tags each step's cost observation with this and prices the next allocation
    from the matching curve, so a declined regime is priced from its own measured per-row steps,
    never from the batched curve's keys (SPEC-27 lead review 12-15). The served b_c4L showed why:
    the batched-phase warmup samples priced key 10 at 41.1 ms while the per-row regime never re-
    measured it (the allocator priced it out and the staleness re-probe only re-prices held
    keys), and the poisoned price locked the per-row cell into rotating 3-of-5-row picks —
    1208 drafted against the batched arm's 1428, wall 13.77 s against 11.43 s. A step the plan
    does not admit (pack wider than the projection tile, a row whose state is not canonical) runs
    per-row whatever the gate says; those samples tag with the gate's mode — rare shapes, and the
    curve's spike distrust absorbs a stray sample."""
    if not VERIFY_BATCH_DISPATCH:
        return "per_row"
    return "per_row" if _verify_restack_unprofitable() else "batched"


# on each layer (``module_cache``): {slot: (per-row slices handed to the row caches, the stacked array they slice)}
_STACKS = "_yunshu_gdn_stacks"


def _memo(layer: Any) -> dict[int, tuple[list, Any]]:
    memo = module_cache.get(layer, _STACKS)
    if memo is None:
        memo = module_cache.put(layer, _STACKS, {})
    return cast("dict[int, tuple[list, Any]]", memo)


def forget(model: Any) -> None:
    """Drop the stacked row states of one model's layers when its engine stops."""
    module_cache.drop(model, _STACKS)


def _stacked(layer: Any, slot: int, caches: list, tag: str = "") -> Any:
    """The rows' ``cache[slot]`` as one [B, ...] array. Rows whose entries are exactly the slices this layer handed out
    after the previous step get that step's output back as is (no copy); any other row set (join, leave, abort,
    commit that replaced an entry) is stacked afresh. ``tag`` names the caller for the memo counters
    (``_STATE["stack_<tag>_s<slot>_hit"/"_miss"]``): a verify window's commit can hand a row an array that is not
    one of the slices this memo tracks (a partial accept keeps ``states[m-1]``, a deferred resolve recomputes), and
    every such round re-concatenates the rows' states — the miss rate times the state size is the re-stack cost
    the batched paths pay over the per-row loop (SPEC-27 lever d diagnostics)."""
    parts = [c[slot] for c in caches]
    memo = _memo(layer).get(slot)
    hit = (
        memo is not None
        and len(memo[0]) == len(parts)
        and all(a is b for a, b in zip(memo[0], parts, strict=True))
    )
    key = f"stack_{tag}_s{slot}_{'hit' if hit else 'miss'}"
    _STATE[key] = _STATE.get(key, 0) + 1
    if tag == "verify" and slot == 0:
        # the measured-shape gate's feed: the decaying miss rate of the conv stack batched verify
        # re-concatenates (_verify_restack_unprofitable reads it; decode-tag stacks do not feed it).
        _STATE["stack_verify_s0_calls"] = _STATE.get("stack_verify_s0_calls", 0) + 1
        miss = 0.0 if hit else 1.0
        ema = _STATE.get("stack_verify_s0_ema")
        _STATE["stack_verify_s0_ema"] = (
            miss
            if ema is None
            else (1.0 - VERIFY_RESTACK_EMA_ALPHA) * ema
            + VERIFY_RESTACK_EMA_ALPHA * miss
        )
    if hit and memo is not None:
        return memo[1]
    return mx.concatenate(parts, axis=0)


def _batched_decode(
    verifier: Any, layer: Any, plan: Any, proj: Any, spans: list, caches: list
) -> Any:
    """One fused decode step for every one-token row ([B, 1] windows) in a single launch.

    The rows' conv windows and recurrent states are read as one stacked [B, ...] array (the previous step's output
    when the rows are unchanged) and the step's outputs go back to the row caches as slices of the new stack, so the
    steady state costs no copies. Each entry is recorded as a one-token final state, so a commit keeps the slice itself. Returns the gated output [1, B, hv * dv], or None when a state is not canonical."""
    prework = _prework()

    hk, hv, dk, dv = plan[8], plan[9], plan[10], plan[11]
    rows = len(spans)
    c_dim = 2 * hk * dk + hv * dv
    for cache in caches:
        conv, state = cache[0], cache[1]
        if not (
            isinstance(conv, mx.array)
            and isinstance(state, mx.array)
            and conv.shape == (1, 3, c_dim)
            and state.shape == (1, hv, dv, dk)
            and state.dtype == mx.float32
        ):
            return None
    conv = _stacked(layer, 0, caches, "decode")
    state = _stacked(layer, 1, caches, "decode")
    split = [c_dim, c_dim + hv * dv, c_dim + hv * dv + hv]
    qkv, z, b, a = mx.split(proj.reshape(rows, 1, -1), split, axis=-1)
    conv_out, state_out, gated = prework.qwen4_batch_decode_step_fused(
        qkv,
        z,
        b,
        a,
        conv,
        plan[2],
        plan[3],
        plan[4],
        plan[5],
        state,
        plan[6],
        plan[7],
        hk,
        hv,
        dk,
        dv,
    )
    memo = _memo(layer)
    for slot, stacked in ((0, conv_out), (1, state_out)):
        parts = [stacked[i : i + 1] for i in range(rows)]
        memo[slot] = (parts, stacked)
        for cache, part in zip(caches, parts, strict=True):
            # a one-token "state" record: commit(1) hands back this very slice (no copy), abort restores the old entry
            cache.record_speculative_states(slot, None, part)
            cache[slot] = part
    for cache in caches:
        if hasattr(cache, "advance"):
            cache.advance(1)
            verifier._helpers()._qwen3_5_advance_lengths_info(cache, 1)
    _STATE["engaged"] += rows
    _STATE["batched"] = _STATE.get("batched", 0) + 1
    return gated.reshape(1, rows, -1)


def _batched_verify_shape(spans: list) -> int | None:
    """The uniform window width this batch of rows can run as ONE verify launch, or None: every
    window the same width of at least 2 tokens (width 1 is the batched decode's job), at most
    MAX_BATCH_ROWS rows. Pure bookkeeping — the canonical-state check lives in ``_batched_verify``,
    which declines with None so the per-row loop takes the rows (SPEC-27 lever d)."""
    if not spans:
        return None
    widths = {e - s for s, e in spans}
    if len(widths) != 1:
        return None
    width = next(iter(widths))
    if width < 2 or len(spans) > MAX_BATCH_ROWS:
        return None
    return int(width)


def _batched_verify(
    verifier: Any,
    layer: Any,
    plan: Any,
    proj: Any,
    spans: list,
    caches: list,
    width: int,
    deferred: bool,
) -> Any:
    """One fused verify launch for rows whose windows are all ``width`` tokens wide
    ([B, width, ...]): the kernel is the single-row verify source with the grid's head axis
    decomposed into (batch row, head) and each row's state passed by its own slot input
    (state0..state15 — no stacked state to re-stack when a commit replaced it, SPEC-27 lever d
    piece 2), so row ``b``'s values are bit-identical to its own per-row ``_qwen4_verify_step``.
    The rollback records are the per-row ones, per row: the conv window for slot 0, and slot 1's
    states or their deferred recomputation. Returns the gated branches packed like the per-row
    loop, or None when a state is not canonical."""
    prework = _prework()
    from yunshu_engine.kernels.omlx_q4 import gdn_verify_fused

    hk, hv, dk, dv = plan[8], plan[9], plan[10], plan[11]
    rows = len(spans)
    c_dim = 2 * hk * dk + hv * dv
    for cache in caches:
        conv, state = cache[0], cache[1]
        if not (
            isinstance(conv, mx.array)
            and isinstance(state, mx.array)
            and conv.shape == (1, 3, c_dim)
            and state.shape == (1, hv, dv, dk)
            and state.dtype == mx.float32
        ):
            return None
    conv = _stacked(layer, 0, caches, "verify")
    # Piece 2 (SPEC-27 lever d): the kernel's state input is per-slot (state0..state15), so each
    # row's cache array is passed as-is — no stacked read, and a commit that replaced a row's
    # state never re-concatenates 2 MB/row x the GDN layers (the ~99.3% verify-miss cost that
    # gated the dispatch off, d84c170f1). The memo[1] write below keeps the decode chain's
    # _stacked(layer, 1, ...) exactly as before; the conv stack stays (48 KB/row, negligible).
    states_list = [c[1] for c in caches]
    # The rows' projected windows in span order: a reshape when the driver packed them
    # contiguously (the steady state), a gather otherwise.
    contiguous = spans == [(b * width, (b + 1) * width) for b in range(rows)]
    if contiguous:
        proj_b = proj[0].reshape(rows, width, -1)
    else:
        proj_b = mx.concatenate([proj[:, s:e] for s, e in spans], axis=0)
    conv_out, window, states, state_out, out = prework.qwen4_batch_verify_step_fused(
        proj_b,
        conv,
        plan[2],
        plan[3],
        plan[4],
        plan[5],
        states_list,
        plan[6],
        plan[7],
        hk,
        hv,
        dk,
        dv,
        not deferred,
    )
    memo = _memo(layer)
    for slot, stacked in ((0, conv_out), (1, state_out)):
        parts = [stacked[i : i + 1] for i in range(rows)]
        memo[slot] = (parts, stacked)
    gated = []
    for b, cache in enumerate(caches):
        cache.record_speculative_window(0, window[b : b + 1], 3)
        cache[0] = conv_out[b : b + 1]
        start = states_list[b]
        final = state_out[b : b + 1]
        if deferred:
            gdn_verify_fused.record_deferred_states(  # type: ignore[attr-defined]  # loaded from the omlx source (_variant)
                cache,
                1,
                start,
                final,
                width,
                functools.partial(
                    prework._qwen4_state_after,
                    proj_b[b : b + 1],
                    conv[b : b + 1],
                    plan[2],
                    plan[3],
                    plan[4],
                    plan[5],
                    start,
                    plan[6],
                    plan[7],
                    hk,
                    hv,
                    dk,
                    dv,
                ),
            )
        else:
            cache.record_speculative_states(1, states[b : b + 1], final)
        cache[1] = final
        if hasattr(cache, "advance"):
            cache.advance(width)
            verifier._helpers()._qwen3_5_advance_lengths_info(cache, width)
        gated.append(out[b : b + 1])
    _STATE["engaged"] += rows
    _STATE["batched_verify"] = _STATE.get("batched_verify", 0) + 1
    if contiguous:
        return out.reshape(1, rows * width, -1)
    return mx.concatenate(gated, axis=1)


def gated_delta_rows(
    verifier: Any,
    layer: Any,
    mixed: Any,
    spans: list,
    masks: list,
    caches: list,
    original: Any,
) -> Any:
    """``gated_delta`` of several rows' windows packed in ``mixed`` [1, N, D] (row ``b`` at
    ``spans[b]``, on ``caches[b]`` with ``masks[b]``); returns the branches packed the same way.

    The in- and out-projections run once over every row (row-exact tiles: each row gets its one-row
    bits whatever the row count, so a row's result equals its own ``gated_delta`` call), so the layer's
    weights are read once per step instead of once per row; the fused step runs per row on its state.
    Rows the plan does not admit, or a pack wider than the projection tile (a one-token decode pack
    up to MAX_DECODE_BATCH_ROWS rows excepted — SPEC-45 L047), take ``gated_delta`` per row.
    """
    prework = _prework()
    from yunshu_engine.kernels.omlx_q4.row_exact_qmv import (  # type: ignore[attr-defined]  # variant module is loaded at runtime
        MAX_ROWS as QMV_ROWS,
    )

    windows = [mixed[:, s:e] for s, e in spans]
    plan = plan_for(layer) if len(spans) > 1 else None
    # SPEC-45 L047 (omlx 5bd00e7f raised their batched decode cap 16 -> 64): a one-token decode
    # pack up to MAX_DECODE_BATCH_ROWS rows stays packed past the generic projection cap — the
    # fused decode kernel's grid scales with the batch (hv*batch, one launch) and the row-exact
    # tiles take any row count the geometry divides (verify packs stay inside PACK_ROWS=16
    # positions anyway, so the cap below only ever bound decode batches).
    decode_pack = (
        len(spans) > 1
        and all(e - s == 1 for s, e in spans)
        and len(spans) <= MAX_DECODE_BATCH_ROWS
    )
    if (
        plan is None
        or (int(mixed.shape[1]) > QMV_ROWS and not decode_pack)
        or not all(
            _row_ok(layer, w, m, c)
            for w, m, c in zip(windows, masks, caches, strict=True)
        )
    ):
        parts = [
            gated_delta(verifier, layer, w, m, c, original)
            for w, m, c in zip(windows, masks, caches, strict=True)
        ]
        return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=1)
    in_rows, out_rows = plan[0], plan[1]
    proj = in_rows(mixed)
    if all(e - s == 1 for s, e in spans) and len(spans) <= MAX_DECODE_BATCH_ROWS:
        got = _batched_decode(verifier, layer, plan, proj, spans, caches)
        if got is not None:
            return out_rows(got)
    width = _batched_verify_shape(spans) if VERIFY_BATCH_DISPATCH else None
    if width is not None and _verify_restack_unprofitable():
        # measured-shape gate (SPEC-27 lead review 12-14): the measured conv re-stack costs more
        # than the launch saves — decline to the bit-identical per-row loop below.
        _STATE["verify_restack_gate_declines"] = (
            _STATE.get("verify_restack_gate_declines", 0) + 1
        )
        width = None
    if width is not None:
        deferred = prework._qwen4_verify_deferred_uniform(caches, width)
        if deferred is not None:
            got = _batched_verify(
                verifier, layer, plan, proj, spans, caches, width, deferred
            )
            if got is not None:
                return out_rows(got)
    gated = []
    for (s, e), cache in zip(spans, caches, strict=True):
        gated.append(prework._qwen4_verify_step(plan, proj[:, s:e], cache))
        if hasattr(cache, "advance"):
            cache.advance(e - s)
            verifier._helpers()._qwen3_5_advance_lengths_info(cache, e - s)
    _STATE["engaged"] += len(spans)
    _STATE["packed"] += 1
    return out_rows(mx.concatenate(gated, axis=1))
