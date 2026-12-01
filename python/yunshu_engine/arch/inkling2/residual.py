# Upstream (derived): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/inkling2/language.py `AttentionResidual.__call__` @ v0.8.1
"""Inkling 2 block attention residual as one kernel at decode (owned modules); every other shape runs the upstream code."""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.arch.inkling2.attn_residual import attn_residual, supported
from yunshu_engine.blocks import owned


class _Query:
    """The residual's query as fp32 (the stock code casts it on every call)."""

    def __init__(self, value):
        self.value = value


class FusedAttentionResidual:
    OWNED_BY = "arch.inkling2.residual"

    def __call__(self, blocks, partial):
        states = mx.stack([*blocks, partial], axis=-2).astype(mx.float32)
        lead = states.shape[:-2]
        flat = states.reshape(-1, *states.shape[-2:])
        query = self._yunshu_query.value
        if not supported(flat, query):
            engagement.count("inkling2_attn_residual_upstream")
            return super().__call__(blocks, partial)
        engagement.count("inkling2_attn_residual")
        out = attn_residual(flat, query, self.normalize_values)
        return out.reshape(*lead, query.shape[0], states.shape[-1])


def install(model: Any) -> int:
    """Own every attention residual module of the language model; the number swapped."""
    from mlx_vlm.models.inkling2.language import AttentionResidual

    n = 0
    for _, module in model.named_modules():
        if isinstance(module, AttentionResidual) and owned.own(
            module, FusedAttentionResidual
        ):
            q = module.query
            module._yunshu_query = _Query(q.reshape(-1, q.shape[-1]).astype(mx.float32))
            mx.eval(module._yunshu_query.value)
            n += 1
    return n
