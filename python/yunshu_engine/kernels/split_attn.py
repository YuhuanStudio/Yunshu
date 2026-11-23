# Patches upstream mlx-vlm symbols (see vendor.json kind=patches; `just vendor-check` flags source changes)
"""Split-invariant prefill, attention over a sliding-window cache (gemma4, deepseek_v4).

MLX's fused attention walks the keys of one call in blocks of 32 (16 on some devices) counted from the FIRST key it is given. A
full-attention layer gives it every key from position 0, so a prompt span that starts on a 64-row boundary sees the same block
grid whatever cut produced it. A sliding-window layer gives it the rotating cache's window: ``min(offset, window - 1)`` old keys
plus the span's own, so the first key sits at a position that moves with the cut and the blocks (hence the order of the float
sums) move with it: a prompt prefilled in one span and in two differ in the last bits.

``aligned_sdpa`` wraps mlx-vlm's ``scaled_dot_product_attention`` (the name every model module binds): inside a prefill scope,
for a span of at least ``MIN_ROWS`` queries with an array mask, it prepends zero keys (and masked columns) so that the first key
sits on a multiple of ``ALIGN`` (64) positions. Masked columns have zero weight, so the extra keys change nothing but the grid.
The first key's position comes from the rotating cache (offset minus the keys it holds); a layer that reads another layer's keys
(no cache of its own) assumes the span starts on a 64-row boundary, which is what the aligned prefill plan guarantees.
"""

from __future__ import annotations

import contextlib
import logging
import sys
from collections.abc import Iterator
from typing import Any

import mlx.core as mx

from .gdn_prefill import split_projection
from .patching import PatchSet

_PATCHES = PatchSet()

logger = logging.getLogger(__name__)

ALIGN = 64  # a multiple of every key block the fused kernels use
MIN_ROWS = 64  # shorter spans are prompt tails (never reused across prompts)
CALLS = {"padded": 0, "direct": 0, "declined": 0, "fused": 0, "unfused": 0}


def _note(kind: str, detail: str = "") -> None:
    CALLS[kind] += 1
    if CALLS[kind] == 1:
        logger.info("split prefill attention engaged: first %s call %s", kind, detail)


@contextlib.contextmanager
def forced_fused() -> Iterator[None]:
    """Inside, MLX's attention runs its fused kernel whatever the query length. Stock picks the fused kernel only from a query
    length of 1024 (head dim 256/512, MLX 14dc9c673 ``use_fallback``) and an unfused matmul-softmax-matmul below it, so a prompt
    prefilled in one long call and in shorter spans took different arithmetic. ``force_fused`` raises where no fused kernel
    exists (that call keeps the stock choice, counted as ``unfused``)."""
    fast = mx.fast
    stock = fast.scaled_dot_product_attention

    def call(*args: Any, **kwargs: Any) -> mx.array:
        try:
            out = stock(*args, force_fused=True, **kwargs)
        except ValueError:
            _note("unfused")
            return stock(*args, **kwargs)  # type: ignore[no-any-return]
        CALLS["fused"] += 1
        return out  # type: ignore[no-any-return]

    fast.scaled_dot_product_attention = call  # type: ignore[assignment]
    try:
        yield
    finally:
        fast.scaled_dot_product_attention = stock  # type: ignore[assignment]


def front_pad(rows: int, keys: int, cache: Any) -> int:
    """How many keys to prepend so the first key sits on an ALIGN boundary of absolute positions."""
    if cache is not None:
        if hasattr(cache, "bits") or hasattr(cache, "dequantize"):
            return 0  # a quantized cache is not stock attention's input
        if hasattr(cache, "max_size") and hasattr(cache, "offset"):
            offset = int(cache.offset)
            held = min(
                offset, int(cache.max_size) - 1 + rows
            )  # old window keys + this span
            return (offset - held) % ALIGN
        return 0  # a full-attention cache holds every key from position 0
    return (
        -(keys - rows)
    ) % ALIGN  # a layer reading another layer's keys; the span starts on a boundary


def _pad_mask(mask: mx.array, pad: int) -> mx.array:
    fill = (
        mx.zeros((*mask.shape[:-1], pad), dtype=mx.bool_)
        if mask.dtype == mx.bool_
        else mx.full((*mask.shape[:-1], pad), -mx.inf, dtype=mask.dtype)
    )
    return mx.concatenate([fill, mask], axis=-1)


def aligned_sdpa(original: Any) -> Any:
    def scaled_dot_product_attention(
        queries, keys, values, cache, scale, mask, sinks=None
    ):
        if not (
            split_projection()
            and queries.ndim == 4
            and int(queries.shape[2]) >= MIN_ROWS
        ):
            return original(queries, keys, values, cache, scale, mask, sinks)
        if not isinstance(mask, mx.array):
            # the first span of a prompt: a causal string (or no mask), nothing to align, still the fused kernel
            _note("direct")
            with forced_fused():
                return original(queries, keys, values, cache, scale, mask, sinks)
        rows, total = int(queries.shape[2]), int(keys.shape[2])
        pad = front_pad(rows, total, cache)
        if not pad:
            _note("direct")
            with forced_fused():
                return original(queries, keys, values, cache, scale, mask, sinks)
        if int(mask.shape[-1]) != total:
            _note("declined", f"mask width {mask.shape[-1]} != keys {total}")
            return original(queries, keys, values, cache, scale, mask, sinks)
        _note("padded", f"rows={rows} keys={total} pad={pad}")
        zeros = (*keys.shape[:2], pad, int(keys.shape[3]))
        keys = mx.concatenate([mx.zeros(zeros, dtype=keys.dtype), keys], axis=2)
        zeros = (*values.shape[:2], pad, int(values.shape[3]))
        values = mx.concatenate([mx.zeros(zeros, dtype=values.dtype), values], axis=2)
        with forced_fused():
            return original(
                queries, keys, values, cache, scale, _pad_mask(mask, pad), sinks
            )

    scaled_dot_product_attention._yunshu_split_attn = True  # type: ignore[attr-defined]
    return scaled_dot_product_attention


def install() -> int:
    """Replace the ``scaled_dot_product_attention`` name in every loaded mlx-vlm model module (they bind it at import)
    by the aligning wrapper. Idempotent; returns the number of module references replaced."""
    from mlx_vlm.models import base

    original = base.scaled_dot_product_attention
    if getattr(original, "_yunshu_split_attn", False):
        return 0
    wrapper = aligned_sdpa(original)
    replaced = 0
    for name, module in list(sys.modules.items()):
        if not name.startswith("mlx_vlm.models.") or module is None:
            continue
        if getattr(module, "scaled_dot_product_attention", None) is original:
            _PATCHES.setattr(module, "scaled_dot_product_attention", wrapper)
            replaced += 1
    return replaced


def uninstall() -> None:
    """Put back every ``scaled_dot_product_attention`` binding ``install`` replaced."""
    _PATCHES.restore()
