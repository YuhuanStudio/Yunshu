# SPDX-License-Identifier: Apache-2.0
"""Preserve oMLX projection routing during Qwen Lightning MTP verification."""

from functools import wraps

import mlx.nn as nn

from yunshu_engine.kernels.patching import PatchSet
from yunshu_engine.kernels import install_registry
from yunshu_engine.kernels.omlx import (
    packed_linear,
    verify_qmm,
    row_exact_qmv,
)


_PATCHES = PatchSet()


def _routes_quantized_linear() -> bool:
    """True while an armed MTP forward owns QuantizedLinear verify routing."""
    return verify_qmm._is_armed() or verify_qmm.is_row_exact_armed()


def apply():
    """Route the Qwen3.5 verifier's projections. Only that verifier's own module names are replaced: the shared
    ``mlx_vlm.speculative.ops.linear`` is every model's, so a route changed there (or in another family's module)
    changes the arithmetic of whatever else the process serves (two Flash-Next rows side by side answered
    differently once a Qwen3.5 model had been loaded)."""
    from mlx_vlm.models.qwen3_5 import speculative_verifier as verifier
    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    if getattr(verifier._target_verify_linear, "_omlx_mtp_batch_linear", False):
        return
    original_linear = verifier._target_verify_linear
    original_linears = verifier._target_verify_linears
    original_quantized = verifier._target_verify_quantized_linear

    @wraps(original_linear)
    def target_verify_linear(linear, x):
        if x.ndim == 3 and (
            x.shape[0] > 1
            or (_routes_quantized_linear() and isinstance(linear, nn.QuantizedLinear))
        ):
            return linear(x)
        return original_linear(linear, x)

    @wraps(original_quantized)
    def target_verify_quantized(linear, x):
        if _routes_quantized_linear() and x.ndim == 3 and x.shape[1] > 1:
            return linear(x)
        return original_quantized(linear, x)

    @wraps(original_linears)
    def target_verify_linears(linears, x):
        if (
            verify_qmm.is_row_exact_armed()
            and x.ndim == 3
            and x.shape[0] * x.shape[1] > 1
            and all(isinstance(linear, nn.QuantizedLinear) for linear in linears)
        ):
            return row_exact_qmv.quantized_linears(linears, x)
        if x.ndim == 3 and (
            x.shape[0] > 1 or (x.shape[1] > 1 and _routes_quantized_linear())
        ):
            return tuple(target_verify_linear(linear, x) for linear in linears)
        return original_linears(linears, x)

    target_verify_linear._omlx_mtp_batch_linear = True
    _PATCHES.setattr(verifier, "_target_verify_linear", target_verify_linear)
    _PATCHES.setattr(verifier, "_target_verify_linears", target_verify_linears)
    _PATCHES.setattr(
        verifier, "_target_verify_quantized_linear", target_verify_quantized
    )

    packed_linear.apply(Qwen3_5BatchInvariantForward)


def uninstall() -> None:
    """Put back the verify helpers (and the packed-linear verifier method) ``apply`` replaced."""
    packed_linear.uninstall()
    _PATCHES.restore()


install_registry.register("kernels.omlx.verify_linear", uninstall, patches=_PATCHES)
