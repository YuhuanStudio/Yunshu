# SPDX-License-Identifier: Apache-2.0
"""Preserve oMLX projection routing during Qwen Lightning MTP verification."""

import sys
from functools import wraps

import mlx.nn as nn
from mlx_vlm.speculative.ops import linear as verify_linear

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
    original = verify_linear._use_target_verify_dense
    if getattr(original, "_omlx_mtp_batch_linear", False):
        return

    @wraps(original)
    def use_verify_dense(linear, x):
        if x.ndim == 3 and (
            x.shape[0] > 1
            or (_routes_quantized_linear() and isinstance(linear, nn.QuantizedLinear))
        ):
            return False
        return original(linear, x)

    original_linears = verify_linear._target_verify_linears
    original_quantized = verify_linear._target_verify_quantized_linear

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
            return tuple(verify_linear._target_verify_linear(linear, x) for linear in linears)
        return original_linears(linears, x)

    from yunshu_engine.kernels import gdn_flavor

    for name in (
        "mlx_vlm.models.qwen3_5.speculative_verifier",
        *gdn_flavor.module_names("qwen4", "language"),
    ):
        language = sys.modules.get(name)
        if language is not None:
            _PATCHES.setattr(language, "_target_verify_linears", target_verify_linears)
            if hasattr(language, "_target_verify_quantized_linear"):
                _PATCHES.setattr(
                    language, "_target_verify_quantized_linear", target_verify_quantized
                )
    _PATCHES.setattr(verify_linear, "_target_verify_linears", target_verify_linears)
    _PATCHES.setattr(
        verify_linear, "_target_verify_quantized_linear", target_verify_quantized
    )
    use_verify_dense._omlx_mtp_batch_linear = True
    _PATCHES.setattr(verify_linear, "_use_target_verify_dense", use_verify_dense)

    from mlx_vlm.models.qwen3_5.speculative_verifier import (
        Qwen3_5BatchInvariantForward,
    )

    packed_linear.apply(Qwen3_5BatchInvariantForward)


def uninstall() -> None:
    """Put back the verify helpers (and the packed-linear verifier method) ``apply`` replaced."""
    packed_linear.uninstall()
    _PATCHES.restore()


install_registry.register("kernels.omlx.verify_linear", uninstall, patches=_PATCHES)
