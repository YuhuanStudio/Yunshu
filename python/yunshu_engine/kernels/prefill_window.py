"""Bounded in-flight prompt spans: at most two decoder layers submitted to the GPU at once, for every model.

MLX keeps a submitted op's buffers alive until its command buffer completes.  A prompt span that is evaluated once, at the end
of the model call, submits every layer's graph together, and the host encodes faster than the GPU runs: all layers'
intermediates are alive at once (Qwen4-35B-A3B, 2048-token span: about 20 GiB of transient above the weights; one layer's is about
0.5 GiB).  ``Window.push(layer outputs)`` submits layer *i* with ``mx.async_eval`` and then waits for layer *i - 1* (completion
of that layer only, not a stream sync), so the GPU always has the next layer queued and the host never runs further ahead.

Two users, one implementation:

- ``Window`` itself, for a prefill loop that is not a call of the model's layer modules (the Qwen4 fused hyper-connection loop);
- ``install(language_model)``, which swaps each decoder layer to a subclass (``blocks.owned.ClassSwaps``, like
  ``kernels.layer_rows``) whose call pushes its outputs into the model's window when the call carries a prompt span
  (``MIN_ROWS`` or more rows).  Decode steps and speculative windows are far below that and pass straight through.
"""

from __future__ import annotations

import functools
import logging
from typing import Any

import mlx.core as mx
from mlx.utils import tree_flatten

from .. import engagement, stall_reporter
from ..blocks.decoder import decoder_layers
from ..blocks.owned import ClassSwaps
from . import install_registry

logger = logging.getLogger(__name__)

MIN_ROWS = 256  # token rows (batch x length) of a layer call from which it is a prompt span; decode and verify windows are below
_SWAPS = ClassSwaps()
_cell = engagement.cheap("prefill_window")  # layer calls that joined the window
_CLASSES: dict[type, type] = {}


def _arrays(tree: Any) -> list[mx.array]:
    # mlx's stub types tree_flatten's result as ``list | str`` (str-unpack is a false positive)
    return [a for _, a in tree_flatten(tree) if isinstance(a, mx.array)]  # type: ignore[str-unpack]


class Window:
    """Two layers in flight: ``push`` submits this layer and waits for the one before it."""

    __slots__ = ("_prev",)

    def __init__(self) -> None:
        self._prev: list[mx.array] = []

    def push(self, *outputs: Any) -> None:
        current = _arrays(outputs)
        if not current:
            return
        _cell[0] += 1
        mx.async_eval(*current)
        if self._prev:
            mx.eval(*self._prev)
            stall_reporter.progress()
        self._prev = current

    def reset(self) -> None:
        self._prev = []


def _rows(args: tuple, kwargs: dict) -> int:
    x = args[0] if args else next(iter(kwargs.values()), None)
    shape = getattr(x, "shape", None)
    if not shape or len(shape) < 2:
        return 0
    n = 1
    for d in shape[:-1]:
        n *= int(d)
    return n


def _hidden(out: Any) -> mx.array | None:
    """The hidden state a layer returned: the array itself, or the first element of a tuple.  Never the rest: a shared-KV layer (Gemma-4)
    also returns cache slices, and evaluating those materialises a context-sized copy per call."""
    if isinstance(out, mx.array):
        return out
    if isinstance(out, (tuple, list)) and out and isinstance(out[0], mx.array):
        return out[0]
    return None


class _Bounded:
    """Marker mixin in front of a decoder layer's own class (its ``__call__`` is built per class by ``_bounded_call``)."""

    _yunshu_prefill_window: Window
    _yunshu_first_layer = False


def _bounded_call(cls: type) -> Any:
    @functools.wraps(cls.__call__)
    def call(self: Any, *args: Any, **kwargs: Any) -> Any:
        out = cls.__call__(
            self, *args, **kwargs
        )  # looked up per call: a patched upstream __call__ stays in effect
        if _rows(args, kwargs) < MIN_ROWS:
            return out
        hidden = _hidden(out)
        if hidden is None:
            return out
        if self._yunshu_first_layer:
            self._yunshu_prefill_window.reset()
        self._yunshu_prefill_window.push(hidden)
        return out

    return call


def install(language_model: Any, covered: int | None = None) -> int:
    """Swap the first ``covered`` decoder layers (None: all) of ``language_model`` to the bounded subclass; the number swapped.
    Idempotent."""
    layers = decoder_layers(language_model)
    if covered is not None:
        layers = layers[:covered]
    # the last covered layer is never pushed: its output feeds only the logits (or only layers that own no cache), which a prompt span
    # without logits never computes, and a forced eval would turn that dead work live (27B: 1 of 64 layers' MLP, about 1.6% of TTFT)
    layers = layers[:-1]
    window = Window()
    n = 0
    for i, layer in enumerate(layers):
        cls = type(layer)
        if issubclass(cls, _Bounded) or not callable(layer):
            continue
        swapped = _CLASSES.get(cls)
        if swapped is None:
            swapped = _CLASSES[cls] = type(
                cls.__name__,
                (_Bounded, cls),
                {
                    "__module__": cls.__module__,
                    "__qualname__": cls.__qualname__,
                    "__call__": _bounded_call(cls),
                },
            )
        _SWAPS.swap(layer, swapped)
        layer._yunshu_prefill_window = window
        layer._yunshu_first_layer = i == 0
        n += 1
    logger.info("prefill window: %d of %d decoder layers swapped", n, len(layers))
    if n:
        install_registry.touched("kernels.prefill_window")
    return n


def uninstall() -> None:
    _SWAPS.restore()


install_registry.register("kernels.prefill_window", uninstall, active=_SWAPS.active)
