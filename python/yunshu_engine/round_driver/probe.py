"""Admission probe for the packed layers: the prefill workspace and the cache cost per token, measured through
the layer's own prefill path (the same ``layer.prefill`` call the driver makes), at load.

``generic.measure_prefill_workspace`` / ``generic.measure_cache_cost`` call the model's upstream forward, which
is what the generic layer runs. The packed Qwen3.5 forward (lane matmuls, packed attention, chunked GDN) and
Flash-Next (HC / QSA / GDN / MoE) run other code with other temporaries, so their probes go through
``layer.prefill`` on a ``Segment`` built as ``RoundDriver`` builds one (its atom block, its long-context block).
Same return shapes as the generic probes, so ``memory_admission.build_gate`` takes either.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import mlx.core as mx

from yunshu_engine.blocks.span import Segment
from yunshu_engine.memory_admission import CacheCost

from .generic import _probe_vocab, cache_arrays


def _bytes(cache: list) -> int:
    return sum(int(a.nbytes) for a in cache_arrays(cache))


def _segment(
    layer: Any,
    cache: list,
    ids: mx.array,
    block: int,
    long_from: int,
    long_block: int,
    split: bool = False,
) -> Segment:
    return Segment(cache, ids, block, long_from, long_block, split=split)


def _span(layer: Any, seg: Segment, start: int) -> Any:
    out = layer.prefill(None, seg, start, start + seg.length)
    mx.eval(out, *cache_arrays(seg.cache))
    return out


def measure_cache_cost(
    layer: Any,
    block: int,
    long_from: int,
    long_block: int,
    n1: int = 256,
    n2: int = 512,
    split: bool = False,
    between: Callable[[], None] = lambda: None,
) -> tuple[int, int, int]:
    """Bytes one more prompt token adds to a row's cache (``persistent``), measured on the layer's own cache
    after two short spans of ``n1`` / ``n2`` tokens; ``(persistent, 0, 0)``: the packed layers keep no
    prefill-only slots. Fixed recurrent / convolution state is retained in ``CacheCost.fixed``."""
    span = _probe_vocab(layer.lm)
    sizes: list[int] = []
    for n in (n1, n2):
        between()
        cache = layer.new_cache()
        ids = (mx.arange(n, dtype=mx.int32) % span) + 1
        _span(
            layer, _segment(layer, cache, ids, block, long_from, long_block, split), 0
        )
        sizes.append(_bytes(cache))
        del cache
        mx.clear_cache()
    return CacheCost.from_samples(n1, n2, (sizes[0], 0, 0), (sizes[1], 0, 0))


def _extend(cache: list, n: int) -> bool:
    """Grow every attention cache of ``cache`` by ``n`` zero positions (K/V and, for a QSA cache, the indexer's
    raw keys and positions), so a span can be probed at a deep context without prefilling it. Recurrent state
    does not grow with context. False when a cache is of a kind this does not know."""
    for c in cache:
        if getattr(c, "keys", None) is not None:
            k, v = c.keys, c.values
            c.update_and_fetch(
                mx.zeros((*k.shape[:-2], n, k.shape[-1]), k.dtype),
                mx.zeros((*v.shape[:-2], n, v.shape[-1]), v.dtype),
            )
            ik = getattr(c, "index_keys", None)
            if ik is not None:
                pos = c.index_position_ids
                start = int(pos.shape[-1])
                ext = mx.arange(start, start + n, dtype=pos.dtype)
                c.update_indexer(
                    mx.zeros((ik.shape[0], n, *ik.shape[2:]), ik.dtype),
                    mx.broadcast_to(ext, (*pos.shape[:-1], n)) + 0,
                )
                c.index_block_keys = None
                c.index_block_ratio = None
        elif getattr(c, "cache", None) is None and getattr(c, "caches", None) is None:
            return False
    return True


def measure_prefill_workspace(
    layer: Any,
    block: int,
    long_from: int,
    long_block: int,
    step: int = 2048,
    deep: int = 32768,
    split: bool = False,
    between: Callable[[], None] = lambda: None,
) -> tuple[int, int] | None:
    """Peak bytes one ``step``-token prefill span needs beyond the cache it grows, through ``layer.prefill``,
    as ``(fixed, per_context_token)`` bytes (see ``generic.measure_prefill_workspace``). Two spans: one at
    context ``step``, one at context ``deep`` (the cache grown with zero positions, not prefilled), so the
    slope is read across a lever long enough for the attention scores and the sparse indexer to show; the
    line through the two. When the cache cannot be grown, three real spans at contexts ``step`` .. ``3 * step``."""
    span = _probe_vocab(layer.lm)
    cache = layer.new_cache()
    work: list[int] = []
    ctx: list[int] = []

    def run(i: int, at: int) -> None:
        between()
        ids = (mx.arange(step, dtype=mx.int32) + i * step) % span + 1
        seg = _segment(layer, cache, ids, block, long_from, long_block, split)
        before_cache = _bytes(cache)
        mx.clear_cache()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        out = _span(layer, seg, at)
        peak = mx.get_peak_memory()
        grown = _bytes(cache) - before_cache
        work.append(max(0, peak - before - grown))
        ctx.append(at)
        del out

    try:
        run(0, 0)
        run(1, step)
        if deep > 2 * step and _extend(cache, deep - 2 * step):
            run(2, deep)
            slope = (work[2] - work[1]) // (deep - step)
            return max(0, work[1] - slope * step), max(0, slope)
        run(2, 2 * step)
        slope = (work[2] - work[0]) // (2 * step)
        return max(0, work[0] - slope * step), max(0, slope)
    finally:
        cache.clear()
        mx.clear_cache()
