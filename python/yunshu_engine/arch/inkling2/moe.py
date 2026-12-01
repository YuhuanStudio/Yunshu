# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/inkling2/language.py `SparseMoE.__call__` @ v0.8.1; kernels follow Quorafind/inkling2-mlx
"""Inkling 2 sparse MoE as four kernels at decode (owned modules); every other shape, an MXFP8 layer or a verify step runs the upstream code."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.arch.inkling2.moe_decode import global_scales, moe_decode, supported
from yunshu_engine.blocks import owned


class _Scales:
    def __init__(self, scales):
        self.scales = scales


class FusedSparseMoE:
    OWNED_BY = "arch.inkling2.moe"

    def __call__(self, x, speculative_verify=False):
        state = getattr(self, "_yunshu_moe", None)
        if speculative_verify or state is None or not supported(self, x):
            engagement.count("inkling2_moe_upstream")
            return super().__call__(x, speculative_verify)
        engagement.count("inkling2_moe_decode")
        act = self.switch_mlp.activation
        return moe_decode(self, x, act.gate_cap, act.up_cap, state.scales)


def install(model: Any) -> int:
    """Own every NVFP4 sparse MoE block of the language model; the number swapped. The router weight becomes fp32 (the stock code casts it per call)."""
    from mlx_vlm.models.inkling2.language import SparseMoE

    n = 0
    for _, module in model.named_modules():
        if not isinstance(module, SparseMoE):
            continue
        sw = module.switch_mlp
        if not all(
            getattr(p, "mode", None) == "nvfp4"
            for p in (sw.gate_proj, sw.up_proj, sw.down_proj)
        ):
            continue
        if owned.own(module, FusedSparseMoE):
            module.gate_weight = module.gate_weight.astype(mx.float32)
            mx.eval(module.gate_weight)
            if supported_layout(module):
                module._yunshu_moe = _Scales(global_scales(module))
            n += 1
    return n


def supported_layout(module) -> bool:
    from mlx_vlm.models.masked_quantized import supports_masked_qmv

    sw = module.switch_mlp
    return all(
        supports_masked_qmv(p, input_alignment=8)
        for p in (sw.gate_proj, sw.up_proj, sw.down_proj)
    )
