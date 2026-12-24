"""MoE router logits in fp32, for every family (one helper: ``router_logits``).

A router's logits pick the experts and weigh them, so a bf16 logit (ulp about 0.03 at magnitude 8) moves a weight by
several per cent. The gate weights are widened once (a quantized gate is dequantized with fp32 scales and biases),
the hidden state is cast in, and top-k and softmax run on the fp32 values. bf16-sourced values are exact in the M5's
reduced-precision matmul, so this holds with ``MLX_ENABLE_TF32`` on or off.

``install`` swaps the router of each sparse-MoE block of a loaded model to a subclass of its own class:

- a plain linear router (Qwen, Mixtral, gpt-oss, MiniMax, ...) returns ``router_logits``; the block subclass then
  rounds the block's output back to the hidden dtype, once, where upstream code would carry fp32 weights on into
  the residual stream;
- a router module of its own (DeepSeek, GLM, ...) computes ``x @ weight.T`` itself: it is handed fp32 ``x`` and
  keeps its own scoring; the block rounds its output back the same way;
- a router whose caller already casts ``x`` to fp32 (MiniMax) is left to its own call.

The Qwen4 kernels that read the gate weights themselves (``omlx_decode.router_gemv``, ``experts.router``) return
fp32 on their own. Counters: ``router_fp32_linear`` / ``_module`` / ``_native`` (calls of the three kinds above).
"""

from __future__ import annotations

import logging
from typing import Any

from .. import engagement
from ..blocks.owned import ClassSwaps
from . import install_registry, moe_rows

logger = logging.getLogger(__name__)

_SWAPS = ClassSwaps()
_CLASSES: dict[tuple[type, type], type] = {}
_CELLS: dict[str, list[int]] = {}
_W32 = "_router_w32"  # per-module cache: (weight it was made from, fp32 weight, fp32 bias or None)


def _count(kind: str) -> None:
    cell = _CELLS.get(kind)
    if cell is None:
        cell = _CELLS[kind] = engagement.cheap(f"router_fp32_{kind}")
    cell[0] += 1


def _widened(linear: Any) -> tuple[Any, Any]:
    """The router's ``(weight, bias)`` in fp32, made once per weight array."""
    import mlx.core as mx

    held = linear.__dict__.get(_W32)
    weight = linear["weight"]
    if held is None or held[0] is not weight:
        if "scales" in linear:  # quantized: dequantize with fp32 scales, exactly
            wide = mx.dequantize(
                weight,
                linear["scales"].astype(mx.float32),
                linear["biases"].astype(mx.float32) if "biases" in linear else None,
                linear.group_size,
                linear.bits,
            )
        else:
            wide = weight.astype(mx.float32)
        bias = linear["bias"].astype(mx.float32) if "bias" in linear else None
        mx.eval(wide, bias)
        held = (weight, wide, bias)
        object.__setattr__(linear, _W32, held)
    return held[1], held[2]


def router_logits(x: Any, linear: Any) -> Any:
    """``x [..., D]`` through a linear router, in fp32."""
    import mlx.core as mx

    weight, bias = _widened(linear)
    y = x.astype(mx.float32) @ weight.T
    return y if bias is None else y + bias


class _LinearRouter:
    """In front of a ``Linear`` / ``QuantizedLinear`` router."""

    def __call__(self, x: Any) -> Any:
        import mlx.core as mx

        if x.dtype == mx.float32:  # the caller widened x itself
            _count("native")
            return super().__call__(x)  # type: ignore[misc]
        _count("linear")
        object.__setattr__(self, "_router_widened", True)
        return router_logits(x, self)


class _ModuleRouter:
    """In front of a router module that computes ``x @ weight.T`` itself."""

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        import mlx.core as mx

        _count("module")
        if x.dtype != mx.float32:
            object.__setattr__(self, "_router_widened", True)
        return super().__call__(x.astype(mx.float32), *args, **kwargs)  # type: ignore[misc]


class _RoundOnce:
    """In front of a sparse-MoE block: the router's fp32 values made its output fp32 (and everything behind it, the K/V
    included); round it back to the input's type, once."""

    def __call__(self, x: Any, *args: Any, **kwargs: Any) -> Any:
        gate = moe_rows.router_of(self)
        object.__setattr__(gate, "_router_widened", False)
        y = super().__call__(x, *args, **kwargs)  # type: ignore[misc]
        if not gate.__dict__.get("_router_widened"):
            return y
        if isinstance(y, tuple):  # (output, router losses or counts)
            return (_back(y[0], x.dtype), *y[1:])
        return _back(y, x.dtype)


def _back(y: Any, dtype: Any) -> Any:
    return y if y.dtype == dtype else y.astype(dtype)


def stock_class(module: Any) -> type:
    """``type(module)`` without this module's swap: the kernels that read a router's weights themselves accept the
    model's exact class only, and the swap changes no weight."""
    cls = type(module)
    base: type = cls.__dict__.get("_router_fp32_base", cls)
    return base


def _swap(module: Any, mixin: type) -> None:
    cls = type(module)
    if issubclass(cls, mixin):
        return
    swapped = _CLASSES.get((cls, mixin))
    if swapped is None:
        swapped = _CLASSES[(cls, mixin)] = type(
            cls.__name__,
            (mixin, cls),
            {
                "__module__": cls.__module__,
                "__qualname__": cls.__qualname__,
                "_router_fp32_base": cls,
            },
        )
    _SWAPS.swap(module, swapped)
    install_registry.touched("kernels.router_fp32")


def install(language_model: Any) -> int:
    """Every sparse-MoE router of ``language_model`` computes in fp32; the number of MoE blocks found. Idempotent."""
    import mlx.nn as nn

    n = 0
    for _, module in getattr(language_model, "named_modules", lambda: [])():
        if not moe_rows.is_sparse_moe(module):
            continue
        n += 1
        gate = moe_rows.router_of(module)
        linear = isinstance(gate, (nn.Linear, nn.QuantizedLinear))
        _swap(gate, _LinearRouter if linear else _ModuleRouter)
        _swap(module, _RoundOnce)
    if n:
        logger.info("MoE routers in fp32: %d blocks", n)
    return n


def uninstall() -> None:
    _SWAPS.restore()


install_registry.register("kernels.router_fp32", uninstall, active=_SWAPS.active)
