# Upstream (derived): jundot/omlx (Apache-2.0) omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py
# Qwen4ExpRMSNorm.__call__: mx.fast.rms_norm over a cached fp32 ``1 + weight`` scale (grouped norms normalise over the
# group axis with weight=None, then multiply the per-group scale). The installed mlx-vlm runs the same math as a
# decomposed @mx.compile graph -- input cast, a materialised square, a row reduction, then the fused rsqrt/scale
# epilogue -- four dispatches per norm where the fused kernel reads x once and keeps the row in registers. The GDN
# q/k norms already take a fused path (kernels/gdn_qk_eps.py); this is the plain centered-weight norm's.
"""``Qwen4ExpRMSNorm.__call__`` with the decomposed compiled graph replaced by ``mx.fast.rms_norm``.

Same math as upstream: ``x * rsqrt(mean(x*x) + eps) * (1 + weight)`` accumulated in fp32, rounded to the input
dtype once at the end. The fp32 scale is cached per weight-array identity (a reload assigns a new array, which
misses the identity check and rebuilds); rounding ``1 + w`` to bf16 would cost half a ULP, so it stays fp32 and
the kernel's output type promotes to fp32 (``result_type(x, weight)``), exactly as upstream's graph does before
its final ``astype``.
"""

from __future__ import annotations

import contextlib
import inspect
from typing import Any

import mlx.core as mx

EXPECTED_SIGNATURE = ("self", "x")


def _language() -> Any:
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    language = qwen4_first_module("language")
    if language is None:
        raise RuntimeError("the installed mlx-vlm has no Qwen4 language module")
    return language


def _scale(self: Any) -> mx.array:
    """``1 + weight`` in fp32, cached per weight-array identity."""
    weight = self.weight
    cached = getattr(self, "_yunshu_norm_scale", None)
    if cached is not None and cached[0] is weight:
        held: mx.array = cached[1]
        return held
    scale: mx.array = 1.0 + weight.astype(mx.float32)
    # a module without a mutable dict keeps no cache: recompute per call, still correct
    with contextlib.suppress(AttributeError):
        object.__setattr__(self, "_yunshu_norm_scale", (weight, scale))
    return scale


def rms_norm_call(self: Any, x: mx.array) -> mx.array:
    dtype = x.dtype
    group_size = self.group_size
    scale = _scale(self)
    if group_size is None:
        out: mx.array = mx.fast.rms_norm(x, scale, self.eps)
        return out.astype(dtype)
    # rms_norm takes a 1-D weight, so a grouped norm cannot hand it the per-group scale;
    # normalise over the group axis and scale afterwards.
    y = x.astype(mx.float32).reshape(*x.shape[:-1], -1, group_size)
    normed: mx.array = mx.fast.rms_norm(y, None, self.eps)
    y = normed * scale.reshape(-1, group_size)
    return y.reshape(x.shape).astype(dtype)


from yunshu_engine.kernels import install_registry
from yunshu_engine.kernels.patching import PatchSet

_PATCHES = PatchSet()


def install(model: Any) -> bool:
    """Replace ``Qwen4ExpRMSNorm.__call__`` (idempotent); raises if upstream's method is not the one this
    replacement was written against. False when the installed mlx-vlm has no Qwen4 module to patch."""
    try:
        cls = _language().Qwen4ExpRMSNorm
    except RuntimeError:
        return False
    current = cls.__call__
    if getattr(current, "_yunshu_fused_norm", False):
        return True
    names = tuple(inspect.signature(current).parameters)
    if names != EXPECTED_SIGNATURE:
        raise RuntimeError(
            f"Qwen4ExpRMSNorm.__call__ is {names}, patched as {EXPECTED_SIGNATURE}: "
            "review kernels/fused_rms_norm.py against the new upstream source (just vendor-check)"
        )
    rms_norm_call._yunshu_fused_norm = True  # type: ignore[attr-defined]
    for _, module in model.named_modules():
        if isinstance(module, cls) and not getattr(
            type(module).__call__, "_yunshu_fused_norm", False
        ):
            _PATCHES.bind(module, "__call__", rms_norm_call)
    return True


def uninstall() -> None:
    """Put back upstream's own ``Qwen4ExpRMSNorm.__call__``."""
    _PATCHES.restore()


install_registry.register(
    "arch.qwen4.kernels.fused_rms_norm", uninstall, patches=_PATCHES
)
