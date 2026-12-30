"""Router, experts and shared expert of a decode / verify step in one launch pair, for the Qwen3.5-MoE layers.

The kernels are oMLX's routed decode (``arch/qwen4/kernels/omlx_decode``): they read a block by structure (a plain router,
quantized split experts, a foldable quantized shared expert), and Qwen3.5-MoE has that structure. Every row runs the
one-token arithmetic on its own routing, so a row does not depend on the rows it shares a step with.

They want the shared expert in the stock quantized layout, so it is left out of the lane conversion; a block they do not take
(a shared-expert gate that is not quantized, another ``top_k``) keeps its lanes and the verifier's own path.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from ... import engagement, module_cache

_PLAN = "_routed_rows_plan"
MAX_WINDOW = 8  # rows of one window launch; a wider step runs in pieces


def _blocks(lm: Any) -> list[Any]:
    layers = getattr(getattr(lm, "model", None), "layers", ())
    return [layer.mlp for layer in layers if hasattr(layer.mlp, "switch_mlp")]


def plan_of(mlp: Any) -> Any:
    """The block's launch plan, or None when the kernels do not take it. Built once, at load, before the prefill kernels
    replace the shared expert's gate by one of their own; it reads weights only."""
    known = module_cache.get(mlp, _PLAN)
    if known is not None:
        return known or None
    from yunshu_engine.arch.qwen4.kernels import omlx_decode

    plan = None
    if omlx_decode.enabled():
        gate_proj = mlp.switch_mlp.gate_proj
        dtype = gate_proj["scales"].dtype if "scales" in gate_proj else mx.bfloat16
        one = mx.zeros((1, mlp.gate.weight.shape[-1]), dtype=dtype)
        plan = omlx_decode.routed_decode_plan(mlp, one)
        if plan is not None and (
            not plan.fold
            or plan.router_logits is None
            or plan.window_gate_up_kernel is None
        ):
            plan = None
    module_cache.put(mlp, _PLAN, plan if plan is not None else False)
    return plan


def stock_layout_paths(lm: Any) -> tuple[str, ...]:
    """The shared experts keep the stock layout when every sparse block goes through the kernels."""
    blocks = _blocks(lm)
    if not blocks or any(plan_of(b) is None for b in blocks):
        return ()
    return ("mlp.shared_expert",)


def step(mlp: Any, rows: mx.array) -> mx.array | None:
    """``[n, D]`` hidden rows through the block, or None when the kernels do not take it."""
    from yunshu_engine.arch.qwen4.kernels import omlx_decode

    plan = plan_of(mlp)
    if plan is None or not omlx_decode.enabled() or rows.dtype != plan.dtype:
        return None
    parts = []
    for lo in range(0, rows.shape[0], MAX_WINDOW):
        part = rows[lo : lo + MAX_WINDOW]
        y = omlx_decode.run_plan(plan, part)
        if y is None:
            return None
        parts.append(y.reshape(part.shape))
    engagement.count("routed_rows")
    return parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=0)
