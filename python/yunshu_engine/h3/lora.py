"""Low-rank adapters for the H3 DiT (``W_eff = W + lora_B @ lora_A``, alpha = rank, strength 1.0), applied as a side
branch so the 8-bit base weights stay as stored. The community Turbo LoRA (larryvrh/MiniMax-H3-Turbo-Lora, Apache-2.0)
is the user of this: it covers the trunk linears (rank 64) and every AdaLN projection (rank 16) and lets the model render in
4-8 steps instead of 20-50.

Keys are the DiT's own module names (``blocks.N.attn.qkv_proj.lora_A.weight`` ...), so attaching is a name lookup.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import mlx.nn as nn

from .dit import MiniMaxH3
from .tensors import load_tensors


class LoRALinear(nn.Module):
    """``base(x) + strength * (x @ A^T) @ B^T`` with ``base`` a ``Linear`` or ``QuantizedLinear``."""

    def __init__(
        self,
        base: nn.Module,
        lora_a: mx.array,
        lora_b: mx.array,
        strength: float = 1.0,
    ):
        super().__init__()
        self.base = base
        self.lora_a = lora_a  # (r, in)
        self.lora_b = lora_b  # (out, r)
        self.strength = strength

    def __call__(self, x: mx.array) -> mx.array:
        y = self.base(x)
        low = (x.astype(self.lora_a.dtype) @ self.lora_a.T) @ self.lora_b.T
        return cast("mx.array", y + (low * self.strength).astype(y.dtype))


def attach_lora(model: MiniMaxH3, path: str | Path, strength: float = 1.0) -> int:
    """Wrap every linear the adapter names. Returns the number of wrapped linears; an unknown name raises (a mismatched
    adapter must never be applied half)."""
    weights = load_tensors(path)
    names = sorted({k.rsplit(".lora_", 1)[0] for k in weights})
    for name in names:
        parent: Any = model
        *parts, leaf = name.split(".")
        for part in parts:
            parent = parent[int(part)] if part.isdigit() else getattr(parent, part)
        base = getattr(parent, leaf, None)
        if not isinstance(base, (nn.Linear, nn.QuantizedLinear)):
            raise KeyError(f"LoRA target '{name}' is not a linear of this model")
        setattr(
            parent,
            leaf,
            LoRALinear(
                base,
                weights[f"{name}.lora_A.weight"],
                weights[f"{name}.lora_B.weight"],
                strength,
            ),
        )
    wrapped = [m for _n, m in model.named_modules() if isinstance(m, LoRALinear)]
    mx.eval([m.lora_a for m in wrapped] + [m.lora_b for m in wrapped])
    return len(names)
