"""A norm whose stored weight is wider than the activations returns the activations' dtype.

MLX promotes ``rms_norm(bf16 x, fp32 weight)`` to fp32. A checkpoint that stores a norm in fp32 then carries
everything behind it in fp32, and the served bf16 kernels decline it (ragged and split attention). The weight
stays fp32; only the result is narrowed. bf16 weights and fp32 activations are unaffected.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx
import mlx.nn as nn


class _KeepsDtype(nn.RMSNorm):
    def __call__(self, x):
        y = super().__call__(x)
        return y.astype(x.dtype) if y.dtype != x.dtype else y


def keep_input_dtype(model: Any) -> int:
    """Mark every fp32-weight ``nn.RMSNorm`` of ``model``; the count."""
    found = 0
    for _, module in model.named_modules():
        if type(module) is nn.RMSNorm and module.weight.dtype == mx.float32:
            module.__class__ = _KeepsDtype
            found += 1
    return found


def narrowed(model: Any) -> bool:
    """Whether ``keep_input_dtype`` marked a norm of ``model`` (its K/V then has another dtype than without the mark)."""
    return isinstance(model, nn.Module) and any(
        isinstance(m, _KeepsDtype) for m in model.modules()
    )
