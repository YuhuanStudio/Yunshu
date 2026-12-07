# Patches upstream mlx-vlm symbols (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Interior checkpoint capture for the causal-window slots of an ``ArraysCache``.

A prompt that runs as one span but stores an APC checkpoint before its end (``blocks.span.rewind_scope``) needs every
sequence-state slot as it was at that position. A causal window (``ArraysCache.update_window``: a convolution's carried
input rows, a token history) is the trailing ``width`` rows of its source, so the value at the checkpoint is the same slice
taken ``rows`` rows earlier. The recurrent slot is recorded by the layer that owns the recurrence (``blocks.gdn_split``).
Outside a rewind scope the patched method is the upstream one.
"""

from __future__ import annotations

import mlx.core as mx

from yunshu_engine.kernels import install_registry
from yunshu_engine.kernels.patching import PatchSet

from . import span

_PATCHES = PatchSet()


def install() -> bool:
    """Patch ``ArraysCache.update_window`` (idempotent)."""
    from mlx_vlm.models.cache import ArraysCache

    original = ArraysCache.update_window
    if getattr(original, "_yunshu_rewind", False):
        return True

    def update_window(self, index, source, width, *, lengths=None):
        state = original(self, index, source, width, lengths=lengths)
        rows = span.rewind_rows()
        if rows and lengths is None:
            start = int(source.shape[1]) - rows - int(width)
            if (
                start >= 0
            ):  # a source too short to hold the window leaves the slot unrecorded: the store is refused
                span.record_rewind(
                    self, index, mx.contiguous(source[:, start : start + int(width)])
                )
        return state

    update_window._yunshu_rewind = True  # type: ignore[attr-defined]
    _PATCHES.setattr(ArraysCache, "update_window", update_window)
    return True


def uninstall() -> None:
    _PATCHES.restore()


install_registry.register("blocks.rewind", uninstall, patches=_PATCHES)
