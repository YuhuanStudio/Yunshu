"""In-memory weight quantization of a loaded language model (``YUNSHU_QUANT_MODE``, a lossy user option)."""

from __future__ import annotations

from typing import Any

from yunshu_engine import engagement


def quantize_on_load(model: Any, mode: str) -> int:
    """Quantize a loaded model's weights in memory (``YUNSHU_QUANT_MODE``: affine / mxfp4 / nvfp4 / mxfp8) and
    return how many layers were quantized.

    Layers without ``to_quantized`` or with a width the group does not divide are skipped, so an already
    quantized checkpoint quantizes nothing: that is counted as the fallback ``weight_quant_noop`` (never as an
    engaged ``weight_quant_on_load``). A mode that is not one of the four raises (a typo is never served
    silently as bf16)."""
    import mlx.nn as nn

    defaults = {
        "affine": (64, 4),
        "mxfp4": (32, 4),
        "nvfp4": (16, 4),
        "mxfp8": (32, 8),
    }
    if mode not in defaults:
        raise ValueError(f"unknown YUNSHU_QUANT_MODE {mode!r}")
    group_size, bits = defaults[mode]

    def _pred(path, module):
        weight = getattr(module, "weight", None)
        return (
            hasattr(module, "to_quantized")
            and weight is not None
            and weight.shape[-1] % group_size == 0
        )

    layers = sum(1 for _, m in model.named_modules() if _pred("", m))
    if not layers:
        from . import fallbacks

        fallbacks.record(
            "weight_quant_noop",
            f"YUNSHU_QUANT_MODE={mode}: no layer is left to quantize (the checkpoint is already quantized)",
        )
        return 0
    nn.quantize(model, group_size, bits, mode=mode, class_predicate=_pred)
    engagement.count("weight_quant_on_load")
    return layers
