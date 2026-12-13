"""Native KV capacity reservation for a prompt's prefill (the round driver reserves once per row).

The logical offset and canonical prefill boundaries stay unchanged; reservation preserves the existing
prefix and APC snapshots keep their detached ownership contract.

Which caches get reserved: the exact ``KVCache`` (dense families), a singleton ``BatchKVCache``
wrapper's backing, and the KVCache subclasses each family declares through the ``defer_cache_types``
registry hook — the same hook ``apc_manager._extra_defer_types`` reads for lazy APC capture. Those are
the classes whose ``update_and_fetch`` keeps the base concatenate-growth rule (Qwen4's ``QSAKVCache``:
a cold prefill with no reserve grew the whole K/V once per chunk — 2260 growth events on a 460K cold
re-prefill, rsi/READY-S4.md), so zero-padding them to the prompt end is value-neutral, exactly what
the APC lookup's hit paths already do (``reserve_checkpoint_capacity(entry, prompt_capacity_tokens)``
and ``_clone_prompt_cache_for_apc(..., min_capacity_tokens=prompt_capacity_tokens)``). Windowed, ring
and compaction subclasses override ``update_and_fetch`` with their own capacity semantics and are not
declared in that hook, so they keep their buffers untouched here.

The capacity rule is the hit path's, call for call: ``prefix_cache_reserve(end)`` -> ``ceil(end/step)*step``
with no max_tokens margin, because the hit path uses none (``prompt_capacity_tokens = len(token_ids)``;
no max_tokens term anywhere in the lookup or reserve path) and decode at depth is tail-managed
(``update_segments``, ``seg_min``), so no decode growth is expected. The step rounding keeps 0..step-1
rows of slack, and a margin would hold RAM the hit path does not.
"""

from __future__ import annotations

from typing import Any, cast

_RESERVED_TYPES: tuple[type, ...] | None = None


def _reserve_types() -> tuple[type, ...]:
    """The family-declared KVCache subclasses to reserve (cached: the driver calls this per segment)."""
    global _RESERVED_TYPES
    if _RESERVED_TYPES is None:
        from yunshu_engine.arch import registry

        _RESERVED_TYPES = tuple(registry.collect("defer_cache_types"))
    return _RESERVED_TYPES


def reserve_prompt_kv(prompt_cache, end: int) -> None:
    """Reserve native KV backing once its first chunk establishes the head shape.

    The logical offset and canonical prefill boundaries stay unchanged. Native
    reservation preserves the existing prefix and APC snapshots keep their
    detached ownership contract. Attention reads the reserved backing's strides.
    """
    from mlx_vlm.models.cache import BatchKVCache, KVCache

    extra = _reserve_types()
    for cache in prompt_cache:
        if type(cache) is KVCache:
            cache.prefix_cache_reserve(end)
        elif extra and isinstance(cache, extra):
            # A family-declared subclass that keeps the base growth rule (e.g. QSAKVCache):
            # the same padding the APC hit paths apply to it at restore.
            cast(Any, cache).prefix_cache_reserve(end)
        elif (
            type(cache) is BatchKVCache
            and cache.keys is not None
            and cache.values is not None
            and cache.keys.shape[0] == 1
            and cache.left_padding.tolist() == [0]
            and cache._right_padding is None
        ):
            # The singleton forward extracts a native view, then merges it back
            # into this batch wrapper after every chunk. Reserve that wrapper's
            # backing so the next native view retains the capacity too.
            row = KVCache()
            row.keys, row.values = cache.keys, cache.values
            row.offset = cache._idx
            row.prefix_cache_reserve(end)
            cache.keys, cache.values = row.keys, row.values
