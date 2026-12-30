# SPDX-License-Identifier: Apache-2.0
"""Preserve oMLX projection routing during Qwen Lightning MTP verification."""

from functools import wraps

import mlx.nn as nn

from yunshu_engine.kernels import install_registry
from yunshu_engine.kernels.omlx import (
    packed_linear,
    row_exact_qmv,
    verify_qmm,
)
from yunshu_engine.kernels.patching import PatchSet
from ...blocks.owned import unbound_class

_PATCHES = PatchSet()


def _routes_quantized_linear() -> bool:
    """True while an armed MTP forward owns QuantizedLinear verify routing."""
    return verify_qmm._is_armed() or verify_qmm.is_row_exact_armed()


def apply(verifier):
    """Route the Qwen3.5 verifier's projections. The route is the Qwen3.5 class's own: the Qwen4 verifier inherits
    that class (and so resolves its module's names), and the shared ``mlx_vlm.speculative.ops.linear`` is every
    model's. A route changed for either changed the arithmetic of whatever else the process served (two Flash-Next
    or Qwen4 rows side by side answered differently once a Qwen3.5 model had been loaded)."""
    cls = type(verifier)

    if getattr(cls._linear, "_omlx_mtp_batch_linear", False):
        return
    original_linear = cls._linear
    original_linears = cls._linears
    original_quantized = cls.quantized_linear

    def route(linear, x) -> bool:
        return x.ndim == 3 and (
            x.shape[0] > 1
            or (_routes_quantized_linear() and isinstance(linear, nn.QuantizedLinear))
        )

    @wraps(original_linear)
    def _linear(self, linear, x):
        if (type(self) is cls or unbound_class(type(self)) is unbound_class(cls)) and route(linear, x):
            return linear(x)
        return original_linear(self, linear, x)

    @wraps(original_quantized)
    def quantized_linear(self, linear, x):
        if (
            (type(self) is cls or unbound_class(type(self)) is unbound_class(cls))
            and _routes_quantized_linear()
            and x.ndim == 3
            and x.shape[1] > 1
        ):
            return linear(x)
        return original_quantized(self, linear, x)

    @wraps(original_linears)
    def _linears(self, linears, x):
        if type(self) is not cls and unbound_class(type(self)) is not unbound_class(cls):
            return original_linears(self, linears, x)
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
            return tuple(self._linear(linear, x) for linear in linears)
        return original_linears(self, linears, x)

    _linear._omlx_mtp_batch_linear = True
    _PATCHES.setattr(cls, "_linear", _linear)
    _PATCHES.setattr(cls, "_linears", _linears)
    _PATCHES.setattr(cls, "quantized_linear", quantized_linear)

    packed_linear.apply(cls)


def uninstall() -> None:
    """Put back the verify helpers (and the packed-linear verifier method) ``apply`` replaced."""
    packed_linear.uninstall()
    _PATCHES.restore()


install_registry.register("kernels.omlx.verify_linear", uninstall, patches=_PATCHES)
