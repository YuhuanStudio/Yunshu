"""Transformer arithmetic shared by the autoregressive blocks and the non-AR engines (MS-072).

The Z-Image text encoder / DiT and the EmbeddingGemma2 encoder keep their own ``nn.Module`` trees (the checkpoint
parameter names), but the math between the projections is the same expression the AR blocks use: head split / merge,
the rotate-half rotary, and the gated feed-forward ``down(act(gate(x)) * up(x))``. Each function is the exact
expression its callers inlined before (same operations in the same order), so outputs are bit-identical.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import mlx.core as mx


def split_heads(x: mx.array, heads: int, head_dim: int) -> mx.array:
    """``[B, S, heads * head_dim]`` projection output -> ``[B, S, heads, head_dim]``."""
    return x.reshape(x.shape[0], x.shape[1], heads, head_dim)


def merge_heads(out: mx.array) -> mx.array:
    """Attention output ``[B, heads, S, D]`` -> ``[B, S, heads * D]``."""
    b, _, s, _ = out.shape
    return out.transpose(0, 2, 1, 3).reshape(b, s, -1)


def rotate_half(x: mx.array) -> mx.array:
    d = x.shape[-1] // 2
    return mx.concatenate([-x[..., d:], x[..., :d]], axis=-1)


def apply_rope_halves(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> tuple[mx.array, mx.array]:
    """Rotate-half rotary on ``[B, S, H, D]`` q / k with ``cos`` / ``sin`` of ``[B, S, D]``."""
    cos = mx.expand_dims(cos, axis=2)
    sin = mx.expand_dims(sin, axis=2)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


def gated_mlp(
    act: Callable[[mx.array], mx.array], gate: Any, up: Any, down: Any, x: mx.array
) -> mx.array:
    """``down(act(gate(x)) * up(x))`` over the three projections (modules or callables)."""
    return cast(mx.array, down(act(gate(x)) * up(x)))
