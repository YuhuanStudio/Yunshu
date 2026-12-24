"""The shared tail of every MTP / drafter head loader: quantize the head modules the checkpoint stored quantized, check that the head's
parameters and the stored tensors are the same set, load strictly. The loaders differ only in how they read the tensors and in
``geometry(path, module)`` (the (bits, group size, mode) of a stored quantized module, or False for a plain one)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast


def load_quantized_head(
    model: Any, weights: dict, geometry: Callable[[str, Any], Any], what: str
) -> None:
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    if any(key.endswith(".scales") for key in weights):
        nn.quantize(model, class_predicate=geometry)
    have = {k for k, _ in cast(list[tuple[str, Any]], tree_flatten(model.parameters()))}
    missing = sorted(have - set(weights))
    extra = sorted(set(weights) - have)
    if missing or extra:
        raise ValueError(
            f"{what} does not match the checkpoint: missing {missing[:6]}, unexpected {extra[:6]}"
        )
    model.load_weights(list(weights.items()), strict=True)
    # an fp32 norm would carry fp32 into the target's bf16 vocabulary head, which MLX then copies to fp32 on every call
    from .kernels.norm_dtype import keep_input_dtype

    keep_input_dtype(model)
