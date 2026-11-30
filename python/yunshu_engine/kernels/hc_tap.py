"""Full hyper-connection stream taps of the target's decoder layers (DeepSeek-V4 family).

Upstream's ``capture_layer_ids`` returns ``h.mean(axis=2)`` per layer (the DSpark taps). A DFlash speculator
trained on the whole stream (``fc`` reads ``len(taps) * hc_mult * hidden`` inputs) needs every hyper-connection
copy, which upstream does not return. ``install`` swaps the class of the tapped layer instances for a subclass
that records the layer output; ``take`` hands the recorded streams of the last upstream call over, flattened
to ``[B, T, len(ids) * hc_mult * hidden]``. Parameters, names and every attribute stay those of the layer.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

from ..blocks.owned import ClassSwaps
from . import install_registry

_SWAPS = ClassSwaps()  # the decoder layers this module tapped, for ``uninstall``

_SINK: dict[int, mx.array] = {}
_CLASSES: dict[type, type] = {}


class _TapMixin:
    _yunshu_tap: int = -1

    def __call__(self, *args: Any, **kwargs: Any) -> mx.array:
        out = super().__call__(*args, **kwargs)  # type: ignore[misc]
        if out.ndim == 4:
            _SINK[self._yunshu_tap] = out
        return out  # type: ignore[no-any-return]


def install(language_model: Any, ids: list[int]) -> list[int]:
    """Tap the layers ``ids`` of ``language_model.model.layers`` (idempotent); returns the ids."""
    layers = language_model.model.layers
    for i in ids:
        layer = layers[i]
        cls = type(layer)
        if not issubclass(cls, _TapMixin):
            tapped = _CLASSES.get(cls)
            if tapped is None:
                tapped = _CLASSES[cls] = type(
                    f"Tap{cls.__name__}", (_TapMixin, cls), {}
                )
            _SWAPS.swap(layer, tapped)
            install_registry.touched("kernels.hc_tap")
        layer._yunshu_tap = i
    return list(ids)


def take(ids: list[int]) -> mx.array | None:
    """The recorded streams of the layers ``ids`` concatenated, ``[B, T, len(ids) * H * D]``, and cleared;
    None when some layer recorded nothing (the call did not run them)."""
    if not ids or any(i not in _SINK for i in ids):
        _SINK.clear()
        return None
    parts = [_SINK[i].reshape(*_SINK[i].shape[:2], -1) for i in ids]
    _SINK.clear()
    return mx.concatenate(parts, axis=-1)


def stash() -> dict[int, mx.array]:
    """The recorded streams, taken out of the module (a row of a lockstep step parks with its own recording)."""
    out = dict(_SINK)
    _SINK.clear()
    return out


def restore(streams: dict[int, mx.array]) -> None:
    """Put a row's own recorded streams back before it runs on."""
    _SINK.clear()
    _SINK.update(streams)


def installed() -> bool:
    """Some decoder layer is tapped (a lockstep step then swaps the recorded streams per row)."""
    return bool(_SWAPS.active())


def active() -> bool:
    return bool(_SINK)


def uninstall() -> None:
    """Put every tapped layer's own class back and drop the recorded streams."""
    _SWAPS.restore()
    _SINK.clear()


install_registry.register("kernels.hc_tap", uninstall, active=_SWAPS.active)
