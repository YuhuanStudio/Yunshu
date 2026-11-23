"""The APC / SSD arithmetic keys of a prefill: the layer plan names them (``LayerPlan.gdn_kernel_id`` /
``linear_kernel_id``); this module only reads the runtime kernel state they depend on."""

from __future__ import annotations

from .arch.plan import EMPTY_PLAN, LayerPlan

__all__ = ["EMPTY_PLAN", "gdn_id", "linear_id"]


def gdn_id(plan: LayerPlan) -> str:
    from .kernels import gdn_prefill

    enabled, chunked = gdn_prefill.install_state()
    return plan.gdn_kernel_id(
        enabled=enabled, chunked=chunked, min_tokens=gdn_prefill.MIN_TOKENS
    )


def linear_id(plan: LayerPlan) -> str:
    from .kernels import arming, nax_prefill

    return plan.linear_kernel_id(
        stock_rows=arming.stock_rows(),
        nax_enabled=nax_prefill.enabled(),
        nax_arith=nax_prefill.arithmetic_id(),
    )
