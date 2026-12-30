"""A norm whose stored weight is wider than the activations returns the activations' dtype.

MLX promotes ``rms_norm(bf16 x, fp32 weight)`` to fp32. A checkpoint that stores a norm in fp32 then carries
everything behind it in fp32, and the served bf16 kernels decline it (ragged and split attention). The weight
stays fp32; only the result is narrowed. bf16 weights and fp32 activations are unaffected.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn

from ..blocks.owned import unbound_class


class _KeepsDtype(nn.RMSNorm):
    def __call__(self, x):
        y = super().__call__(x)
        return y.astype(x.dtype) if y.dtype != x.dtype else y


def keep_input_dtype(model: Any, *, keep_final: bool = False) -> int:
    """Mark every fp32-weight ``nn.RMSNorm`` of ``model``; the count. ``keep_final``: not the norm before the
    vocabulary head (the one outside the layers), whose wide output costs one head product and keeps the logits'
    precision."""
    found = 0
    for name, module in model.named_modules():
        if keep_final and name.split(".")[-1] == "norm" and "layers" not in name:
            continue
        if (
            unbound_class(type(module)) is nn.RMSNorm
            and module.weight.dtype == mx.float32
        ):
            module.__class__ = _KeepsDtype
            found += 1
    return found


def serve(language_model: Any) -> int:
    """For a served target, when ``YUNSHU_BF16_ACTIVATIONS`` asks for it: all norms but the final one; the count."""
    from .. import settings

    if not settings.get("YUNSHU_BF16_ACTIVATIONS"):
        return 0
    return keep_input_dtype(language_model, keep_final=True)


def narrowed(model: Any) -> bool:
    """Whether ``keep_input_dtype`` marked a norm of ``model`` (its K/V then has another dtype than without the mark)."""
    return isinstance(model, nn.Module) and any(
        isinstance(m, _KeepsDtype) for m in model.modules()
    )
