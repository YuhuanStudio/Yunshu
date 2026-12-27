# SPDX-License-Identifier: Apache-2.0
# Upstream (derived): raullenchai/Rapid-MLX (Apache-2.0), rapid_mlx/kernels/qwen4_moe_prefill.py @ ebfc1dcc (vendor.json)
"""Routed-expert prefill on the grouped GEMM, for any ``SwitchGLU`` whose projections the kernel reads.

The 256-bin counting sort (``_count_blocks_kernel``, ``_scan_offsets_kernel``, ``_scatter_perm_kernel``) is
Rapid-MLX's (Apache-2.0, ebfc1dcc), Metal sources verbatim; the GEMM is ``kernels/moe_grouped_gemm``.

The path is taken by structure, never by family name: affine q4 group 64 bf16 up / gate / down projections, a NAX
qualified device, a span longer than the decode block and at least ``route_floor`` routes. It is also only taken
after ``certify`` has compared it with the module's OWN call, bit for bit, on the module's own weights, on this
machine at load: a model nobody measured cannot get other numbers from it.

Route floor: a conservative bound, not a timed probe. ``MIN_ROUTES`` (2048) is the floor measured on the 256-expert
Qwen4 checkpoint (below about 1024 routes ``gather_qmm``'s sorted kernel changes its reduction and the two differ by
a few ulps); for other expert counts it is raised to ``ROUTES_PER_EXPERT`` routes per expert on average, and the
self-test runs at the floor itself with runs of 1..12 routes of one expert.
"""

from __future__ import annotations

import time
from functools import cache
from typing import Any

import mlx.core as mx
from mlx_vlm.models.linear import DECODE_BLOCK_SIZE

from yunshu_engine import engagement, fallbacks, module_cache
from yunshu_engine.blocks.owned import base_class
from yunshu_engine.kernels import moe_grouped_gemm as grouped

MIN_ROUTES = 2048
ROUTES_PER_EXPERT = 8
# the mark ``certify`` leaves on a switch module that passed its self-test
_CERTIFIED = "_yunshu_grouped_prefill"


@cache
def _count_blocks_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="yunshu_moe_count_blocks",
        input_names=["indices"],
        output_names=["block_counts"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x, bid=threadgroup_position_in_grid.x;
        uint n=uint(indices_shape[0]); threadgroup atomic_uint hist[E];
        if (tid<E) atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=bid*1024+tid; i<min(n,(bid+1)*1024); i+=256)
            atomic_fetch_add_explicit(&hist[indices[i]], 1u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid<E) block_counts[bid*E+tid]=atomic_load_explicit(&hist[tid], memory_order_relaxed);
        """,
    )


@cache
def _scan_offsets_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="yunshu_moe_scan_offsets",
        input_names=["block_counts"],
        output_names=["block_offsets", "expert_offsets"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x, lane=tid%32, sg=tid/32;
        uint nb=uint(block_counts_shape[0]), total=0; threadgroup uint sums[8];
        if (tid<E) for (uint b=0; b<nb; ++b) {
            block_offsets[b*E+tid]=total; total+=block_counts[b*E+tid];
        }
        uint prefix=simd_prefix_exclusive_sum(total); if (lane==31) sums[sg]=prefix+total;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg==0) {
            uint v=lane<8?sums[lane]:0, p=simd_prefix_exclusive_sum(v);
            if (lane<8) sums[lane]=p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint expert_base=prefix+sums[sg];
        if (tid<E) expert_offsets[tid]=expert_base; if (tid==E-1) expert_offsets[E]=expert_base+total;
        if (tid<E) for (uint b=0; b<nb; ++b) block_offsets[b*E+tid]+=expert_base;
        """,
    )


@cache
def _scatter_perm_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="yunshu_moe_scatter_perm",
        input_names=["indices", "block_offsets"],
        output_names=["tok_idx", "idx_sorted", "inv_order"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x, bid=threadgroup_position_in_grid.x;
        uint n=uint(indices_shape[0]); threadgroup atomic_uint cursor[E];
        if (tid<E) atomic_store_explicit(&cursor[tid], block_offsets[bid*E+tid], memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint flat=bid*1024+tid; flat<min(n,(bid+1)*1024); flat+=256) {
            uint e=indices[flat], pos=atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed);
            tok_idx[pos]=flat/K; idx_sorted[pos]=e; inv_order[flat]=pos;
        }
        """,
    )


def _counting_sort_perm(
    indices: mx.array, num_experts: int
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """The (token, sorted expert, inverse, per-expert offsets) of a counting sort: one pass of
    histograms instead of the double argsort, and the row map the grouped GEMM reads X through."""
    k, n = indices.shape[-1], indices.size
    flat = indices.flatten().astype(mx.uint32)
    nb = (n + 1023) // 1024
    spec: dict[str, Any] = dict(template=[("E", num_experts)], threadgroup=(256, 1, 1))
    spec.update(output_shapes=[(nb, num_experts)], output_dtypes=[mx.uint32])
    counts = _count_blocks_kernel()(inputs=[flat], grid=(256 * nb, 1, 1), **spec)
    spec.update(
        output_shapes=[(nb, num_experts), (num_experts + 1,)],
        output_dtypes=[mx.uint32] * 2,
    )
    offsets, expert_offsets = _scan_offsets_kernel()(
        inputs=counts, grid=(256, 1, 1), **spec
    )
    tok, idx, inv = _scatter_perm_kernel()(
        inputs=[flat, offsets],
        template=[("E", num_experts), ("K", k)],
        grid=(256 * nb, 1, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(n,)] * 3,
        output_dtypes=[mx.uint32] * 3,
    )
    return tok, idx, inv, expert_offsets


def route_floor(num_experts: int) -> int:
    return max(MIN_ROUTES, ROUTES_PER_EXPERT * num_experts)


_CELLS: dict[str, list[int]] = {}  # per-reason cells, created on first use


def note_decline(reason: str) -> None:
    """Count a declined span (the unlocked counter ``kernels.select`` uses for the same purpose)."""
    cell = _CELLS.get(reason)
    if cell is None:
        cell = _CELLS[reason] = engagement.cheap(
            f"moe_prefill_grouped.declined.{reason}"
        )
    cell[0] += 1


def layout_reason(mlp: Any) -> str | None:
    """The part of the condition that needs no input: a resident switch with up / gate / down projections."""
    if getattr(mlp, "arena", None) is not None or not all(
        hasattr(mlp, name)
        for name in ("up_proj", "gate_proj", "down_proj", "activation")
    ):
        return "switch_layout"
    return None


def _three_way(sw: Any) -> bool:
    """``sw`` holds gate / up / down projections with one stacked matrix per expert."""
    return all(
        getattr(getattr(getattr(sw, name, None), "weight", None), "ndim", 0) == 3
        for name in ("gate_proj", "up_proj", "down_proj")
    )


def _is_switch_linear(value: Any) -> bool:
    return any("SwitchLinear" in c.__name__ for c in type(value).__mro__)


def _looks_routed(value: Any) -> bool:
    """A routed-expert call by its shape (the gate / up / down trio), or a ``Switch*`` call that has another shape and
    so has to be counted as refused. A single switch projection is neither."""
    if not callable(value):
        return False
    if _is_switch_linear(value):
        return False
    return _three_way(value) or any("Switch" in c.__name__ for c in type(value).__mro__)


def routed_modules(language_model: Any) -> list[tuple[Any, Any]]:
    """``(holder, switch)`` for every routed-expert call hanging on a module of ``language_model``, whatever the
    attribute is called (``switch_mlp``, ``switch_glu``, ``experts``, ...). A module that runs its own switch
    projections without such a call (moondream3, diffusion_gemma, ergo) is listed as both, to be refused by name."""
    found: list[tuple[Any, Any]] = []
    seen: set[int] = set()
    for _, holder in getattr(language_model, "named_modules", lambda: [])():
        values = list(vars(holder).values())
        if isinstance(holder, dict):  # an mlx module keeps its submodules as items
            values += list(holder.values())
        for value in values:
            if id(value) not in seen and _looks_routed(value):
                seen.add(id(value))
                found.append((holder, value))
        own = sum(_is_switch_linear(v) for v in {id(v): v for v in values}.values())
        if own >= 2 and not _looks_routed(holder) and id(holder) not in seen:
            seen.add(id(holder))
            found.append((holder, holder))
    return found


def _stock_call(mlp: Any) -> bool:
    """The call is upstream's own ``SwitchGLU.__call__``: the one the grouped path reproduces."""
    from mlx_lm.models.switch_layers import SwitchGLU as TextSwitch
    from mlx_vlm.models.switch_layers import SwitchGLU

    call = base_class(type(mlp)).__call__
    return call is SwitchGLU.__call__ or call is TextSwitch.__call__


def decline_reason(
    mlp: Any, x: mx.array, num_experts: int, k: int, *, probe: bool = True
) -> str | None:
    """Why ``x`` ``[B, L, D]`` with ``k`` routes per position cannot run on the grouped GEMM (None when it can)."""
    if not mx.metal.is_available():
        return "no_metal"
    if x.ndim != 3 or x.shape[1] <= 1:
        return "decode_or_rank"
    if x.shape[1] <= DECODE_BLOCK_SIZE:
        return "short_window"
    m = x.shape[0] * x.shape[1] * k
    sized = 1 <= k <= 16 and 1 <= num_experts <= 256 and m >= 64
    if x.shape[-1] % 8 != 0 or not sized:
        return "dims"
    if m < route_floor(num_experts):
        return "few_routes"
    reason = layout_reason(mlp)
    if reason is not None:
        return reason
    for proj in (mlp.up_proj, mlp.gate_proj, mlp.down_proj):
        reason = grouped.decline_reason(proj, x.dtype, num_experts, m, probe=probe)
        if reason is not None:
            return reason
    return None


def routed_rows(
    mlp: Any, x: mx.array, inds: mx.array, num_experts: int
) -> tuple[mx.array, mx.array] | None:
    """``(ys, inv)``: the down outputs ``[m, D]`` grouped by expert and the row of each route (``ys[inv]`` is route
    order). ``x`` ``[B, L, D]``, ``inds`` ``[B, L, k]``. None when a GEMM declines."""
    tok, _idx, inv, offsets = _counting_sort_perm(inds, num_experts)
    m = int(inds.size)
    up = grouped.moe_grouped_gemm(x, mlp.up_proj, offsets, m, tok_idx=tok)
    gate = grouped.moe_grouped_gemm(x, mlp.gate_proj, offsets, m, tok_idx=tok)
    if up is None or gate is None:
        return None
    ys = grouped.moe_grouped_gemm(mlp.activation(up, gate), mlp.down_proj, offsets, m)
    return None if ys is None else (ys, inv)


def switch_outputs(mlp: Any, x: mx.array, inds: mx.array) -> mx.array | None:
    """The switch module's own value ``[B, L, k, D]`` on the grouped GEMM, or None (a decline, counted)."""
    experts = int(mlp.up_proj.num_experts)
    reason = decline_reason(mlp, x, experts, int(inds.shape[-1]))
    if reason is None:
        got = routed_rows(mlp, x, inds, experts)
        if got is not None:
            engagement.count("moe_prefill_grouped")
            ys, inv = got
            return ys[inv].reshape(*inds.shape, ys.shape[-1])
        reason = "gemm_declined_after_admission"
    note_decline(reason)
    return None


def certified(mlp: Any) -> bool:
    return module_cache.get(mlp, _CERTIFIED) is True


def _self_test_inputs(
    width: int, experts: int, routes: int
) -> tuple[mx.array, mx.array]:
    """A span of at least ``routes`` routes (8 per position): half the routes spread over all experts, half in runs
    of 1..12 routes of one expert, so both the large and the few-row kernels of the stock gather are met."""
    k = 8
    length = max((routes + k - 1) // k, DECODE_BLOCK_SIZE + 1)
    n = length * k
    keys = mx.random.split(mx.random.key(17), 2)
    x = (mx.random.normal((1, length, width), key=keys[0]) * 0.5).astype(mx.bfloat16)
    spread = mx.random.randint(0, experts, (n - n // 2,), key=keys[1])
    runs: list[int] = []
    run, expert = 1, 0
    while len(runs) < n // 2:
        runs += [expert % experts] * run
        run, expert = run % 12 + 1, expert + 1
    inds = mx.concatenate([spread, mx.array(runs[: n // 2])]).astype(mx.uint32)
    return x, inds.reshape(1, length, k)


def certify(mlp: Any) -> str | None:
    """Mark ``mlp`` for the grouped prefill path if it equals the module's own call bit for bit on this machine with
    the module's own weights, at the route floor, just above it and at twice it; else the reason it is not."""
    module_cache.put(
        mlp, _CERTIFIED, False
    )  # an earlier pass never outlives a later refusal
    reason = layout_reason(mlp)
    if reason is not None:
        return reason
    if not _stock_call(mlp):
        return "own_call"
    try:
        reason = _self_test(mlp)
    except Exception as e:  # a path nobody asked for never ends a load
        return f"self_test_error:{type(e).__name__}"
    if reason is None:
        module_cache.put(mlp, _CERTIFIED, True)
    return reason


def _self_test(mlp: Any) -> str | None:
    experts = int(mlp.up_proj.num_experts)
    floor = route_floor(experts)
    width = int(mlp.up_proj.input_dims)
    length = max(floor // 8, DECODE_BLOCK_SIZE + 1)
    reason = decline_reason(mlp, mx.zeros((1, length, width), mx.bfloat16), experts, 8)
    if reason is not None:
        return reason
    # an owned module's own class: never this path, so the reference is the module's stock arithmetic
    own_call = base_class(type(mlp)).__call__
    for routes in (floor, floor + 24, 2 * floor):
        x, inds = _self_test_inputs(width, experts, routes)
        want = own_call(mlp, x, inds)
        got = routed_rows(mlp, x, inds, experts)
        if got is None:
            return "gemm_declined_after_admission"
        ys, inv = got
        out = ys[inv].reshape(want.shape)
        mx.eval(want, out)
        if out.dtype != want.dtype or not mx.array_equal(out, want).item():
            return "self_test_differs"
    return None


def _shape_key(mlp: Any) -> tuple:
    projections = tuple(
        (
            getattr(getattr(p, "weight", None), "shape", None),
            getattr(p, "bits", None),
            getattr(p, "group_size", None),
            getattr(p, "mode", None),
        )
        for p in (mlp.up_proj, mlp.gate_proj, mlp.down_proj)
    )
    return (*projections, type(mlp.activation).__name__, base_class(type(mlp)))


def certify_model(language_model: Any) -> dict[str, Any]:
    """``certify`` the first routed module of every distinct projection shape (with its activation and class) and give the others of
    that shape its verdict; ``{"certified": n, "refused": {reason: modules}}``."""
    t0 = time.perf_counter()
    verdicts: dict[tuple, str | None] = {}
    passed = 0
    refused: dict[str, int] = {}
    for _, mlp in routed_modules(language_model):
        reason = layout_reason(mlp)
        if reason is None:
            shape = _shape_key(mlp)
            if shape not in verdicts:
                verdicts[shape] = certify(mlp)
            reason = verdicts[shape]
        module_cache.put(mlp, _CERTIFIED, reason is None)
        if reason is None:
            passed += 1
        else:
            refused[reason] = refused.get(reason, 0) + 1
            fallbacks.record(
                "moe_prefill_grouped_refused", f"{type(mlp).__name__}: {reason}"
            )
            engagement.count(f"moe_prefill_grouped.refused.{reason}")
    seconds = round(time.perf_counter() - t0, 3)
    return {"certified": passed, "refused": refused, "seconds": seconds}
