# SPDX-License-Identifier: Apache-2.0
# Upstream (derived): raullenchai/Rapid-MLX (Apache-2.0), rapid_mlx/kernels/qwen4_moe_prefill.py @ ebfc1dcc (vendor.json)
"""The served Qwen4 MoE block on the grouped-GEMM prefill: its own router and shared expert, one fused combine.

Derived from raullenchai/Rapid-MLX (https://github.com/raullenchai/Rapid-MLX, Apache-2.0),
rapid_mlx/kernels/qwen4_moe_prefill.py @ ebfc1dcc: the fused epilogue (``_combine_kernel``: post-down scatter, score
weighting, top-k sum and the gated shared-expert add in one launch; MLX 0.32.5 bf16/fp16 weighted sums accumulate
sequentially in T and Sigmoid evaluates 1/(1+precise::exp(abs(x))) in T, the combine mirrors both). The counting
sort, the admission and the self-test are shared (``kernels/moe_prefill``). ``install`` wraps
``Qwen4ExpSparseMoeBlock.__call__``, the raw layer loop's ``self.mlp(mixed)``; a decline runs the original block call.
"""

from __future__ import annotations

import logging
from functools import cache
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.kernels import moe_prefill

logger = logging.getLogger(__name__)


@cache
def _combine_kernel() -> Any:
    return mx.fast.metal_kernel(
        name="qwen4_moe_combine",
        input_names=["y_sorted", "inv_order", "scores", "shared", "glog"],
        output_names=["out"],
        source=r"""
        uint tid=thread_position_in_threadgroup.x; size_t tok=threadgroup_position_in_grid.y;
        threadgroup uint tg_pos[K]; threadgroup float tg_w[K], tg_sg;
        if (tid<K) { tg_pos[tid]=inv_order[tok*K+tid]; tg_w[tid]=float(scores[tok*K+tid]); }
        if (tid==0) {
            T gx=glog[tok]; auto y=1/(1+metal::precise::exp(metal::abs(gx))); tg_sg=float(T((gx<0)?y:1-y));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        constexpr uint VECS=H/8; for (uint j=tid; j<VECS; j+=256) {
            union Pack { uint4 v; T e[8]; } acc, val, sh;
            for (uint i=0; i<8; ++i) acc.e[i]=T(0);
            for (uint k=0; k<K; ++k) {
                val.v=reinterpret_cast<device const uint4*>(y_sorted)[size_t(tg_pos[k])*VECS+j];
                for (uint i=0; i<8; ++i)
                    acc.e[i]=T(float(acc.e[i])+float(T(float(val.e[i])*tg_w[k])));
            }
            sh.v=reinterpret_cast<device const uint4*>(shared)[tok*VECS+j];
            for (uint i=0; i<8; ++i) acc.e[i]=T(float(acc.e[i])+float(T(tg_sg*float(sh.e[i]))));
            reinterpret_cast<device uint4*>(out)[tok*VECS+j]=acc.v;
        }
        """,
    )


def fused_combine(
    y_sorted: mx.array,
    inv_order: mx.array,
    scores: mx.array,
    shared: mx.array,
    glog: mx.array,
) -> mx.array:
    """Scatter the sorted expert rows back, weight by the router scores, sum the top-k and add
    the gated shared expert — one launch, in the same T arithmetic as the elementwise form
    ``(y[inv] * scores).sum(-2) + mx.sigmoid(glog) * shared``."""
    b, s, h = shared.shape
    out: mx.array = _combine_kernel()(
        inputs=[y_sorted, inv_order, scores, shared, glog],
        template=[("T", shared.dtype), ("K", scores.shape[-1]), ("H", h)],
        grid=(256, b * s, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[shared.shape],
        output_dtypes=[shared.dtype],
    )[0]
    return out


_ENGAGED_LOGGED = False
_STATE: dict[str, Any] = {"installed": False, "original": None, "glog": None}


def prefill_decline_reason(block: Any, x: mx.array) -> str | None:
    """Why this MoE block cannot take the fused prefill path on this input (None when it can): training, the shared
    conditions (``kernels/moe_prefill``) and this machine's self-test of the block's switch module."""
    if getattr(block, "training", False):
        return "training"
    mlp = getattr(block, "switch_mlp", None)
    reason = moe_prefill.decline_reason(
        mlp, x, int(getattr(block, "num_experts", 0)), int(getattr(block, "top_k", 0))
    )
    if reason is None and not moe_prefill.certified(mlp):
        return "not_certified"
    return reason


def install() -> bool:
    """Wrap ``Qwen4ExpSparseMoeBlock.__call__`` so the served prefill spans take the fused path
    when admitted (idempotent). Every decline — and the raw model's own decode spans — falls
    through to the original stock call, byte for byte. False when mlx-vlm has no Qwen4 module."""
    if _STATE["installed"]:
        return True
    try:
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        language = qwen4_first_module("language")
    except Exception:  # noqa: BLE001 - no Qwen4 module in mlx-vlm
        return False
    cls = getattr(language, "Qwen4ExpSparseMoeBlock", None) if language else None
    glog = getattr(language, "_row_invariant_quantized_projection", None)
    if cls is None or glog is None:
        return False
    _STATE["glog"] = glog
    _STATE["original"] = cls.__call__
    cls.__call__ = _fused_call
    # the shared switch-level install leaves this block's modules alone
    cls.OWNS_ROUTED_SPAN = True
    _STATE["installed"] = True
    return True


def _fused_call(block: Any, x: mx.array) -> mx.array:
    """The patched block call: the fused path when admitted, else the original stock call."""
    reason = prefill_decline_reason(block, x)
    if reason is None:
        got = fused_prefill(block, x)
        if got is not None:
            return got
        moe_prefill.note_decline("gemm_declined_after_admission")
    else:
        moe_prefill.note_decline(reason)
    return cast(mx.array, _STATE["original"](block, x))


def fused_prefill(block: Any, x: mx.array) -> mx.array | None:
    """The stock block's arithmetic with the routed span on the grouped GEMM.

    Every non-routed piece is the stock block's own call: the same gate Linear, the same precise
    softmax, the same argpartition / take_along / normalization, the same ``shared_expert(x)``, and
    the same pre-sigmoid shared-gate projection that ``_shared_expert_scale`` applies ``mx.sigmoid``
    to (the combine kernel mirrors that sigmoid). The routed span replaces the stock's sorted-
    gather-and-unsort SwitchGLU call: at every admitted size the stock sorts (``indices.size >= 64``
    is part of the admission) and the grouped GEMM is probed bit-identical to the sorted
    ``gather_qmm``, so an engaged call reproduces the stock output when the geometry probe passes.
    None when a GEMM declines after admission or a dtype the kernel reads as T does not match."""
    gates = mx.softmax(block.gate(x), axis=-1, precise=True)
    k = int(block.top_k)
    inds = mx.stop_gradient(mx.argpartition(gates, kth=-k, axis=-1)[..., -k:])
    scores = mx.take_along_axis(gates, inds, axis=-1)
    if getattr(block, "norm_topk_prob", True):
        scores = scores / scores.sum(axis=-1, keepdims=True)

    shared_y = block.shared_expert(x)
    glog = _STATE["glog"](block.shared_expert_gate, x)

    got = moe_prefill.routed_rows(block.switch_mlp, x, inds, int(block.num_experts))
    if got is None:
        return None
    ys, inv = got
    m = int(inds.size)
    if scores.dtype != shared_y.dtype or glog.dtype != shared_y.dtype:
        return None
    global _ENGAGED_LOGGED
    engagement.count("moe_prefill_grouped")
    if not _ENGAGED_LOGGED:
        _ENGAGED_LOGGED = True
        logger.info("[qwen4-moe-prefill] fused MoE prefill engaged (m=%d routes)", m)
    return fused_combine(ys.reshape(m, 1, -1), inv, scores, shared_y, glog)
