"""Reference snapshots of prefix-cache entries: a checkpoint that points at the row's own buffers instead of copying them.

A prefix-cache checkpoint is a copy of the row's cache at a grid length. At 1M tokens on Qwen4-35B-A3B that copy is 25 GiB beside the live
20 GiB cache and the weights: the store is refused or the box swaps. A row's cache is dead once the row finishes, so its buffers can become
the checkpoint (a move) when three things hold, which this module declares per cache type and enforces:

* what the cache mutates in place (the K/V buffers: ``keys[..., a:b, :] = new``) is only ever appended to, so the first ``n`` positions of a
  buffer never change while the row decodes; a snapshot holds the same array object (an alias, no node pins the buffer, so appends still
  update it in place), records ``n`` and takes the ``[..., :n, :]`` view at ``seal`` time, when the row is finished and nothing appends;
* what the cache replaces (the recurrent state, the indexer's keys: ``cache[i] = new``, ``index_keys = concatenate(...)``) leaves the old array
  object untouched, so the alias keeps the value it had when the snapshot was taken, at no cost;
* a buffer that GROWS (``keys = concatenate([keys, new_chunk])`` when the capacity runs out) leaves the alias on the old buffer while the row moves
  to a new one, so the snapshot pins a second copy until the row ends: ``reference_safe_growth`` tells the driver to size the buffers up front
  (a row whose capacity covers prompt + max_tokens never grows).

Every cache type declares ``ReferenceSupport(ready, reason)``; ``not yet`` types are listed with why, so a family is never silently half-wired:
``census`` reports a row's caches by type and ``snapshot`` returns None (the caller copies as before) for any type that is not ready.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ReferenceSupport:
    ready: bool
    reason: str


_REGISTRY: dict[str, ReferenceSupport] = {}

# Below this size the extra tail forward can cost more than the restore clone
# (B-637: 30K loses, 80K starts winning). Only the newest checkpoint gets room.
# 1.25 GiB (Qwen4: 65,536 tokens) wins on speed; its quality verdict is open, so the
# tip follows REFERENCE_MIN_GB's default until the whole gate says PASS (12-27).
TIP_REFERENCE_MIN_BYTES = 4 << 30


def wants_reference(
    kv_bytes: int, padded_bytes: int, budget: int | None, *, tip: bool = True
) -> bool:
    """Keep the large-prompt copy-avoidance rule, plus an affordable conversation tip.

    REFERENCE_MIN_GB still selects large checkpoints even when padding cannot fit;
    zero still disables references. The smaller tip must fit, including its room,
    in the existing RAM budget. Eviction at store remains authoritative.
    """
    from . import settings

    minimum = float(settings.get("YUNSHU_APC_REFERENCE_MIN_GB")) * (1 << 30)
    return minimum > 0 and (
        kv_bytes >= minimum
        or (
            tip
            and kv_bytes >= TIP_REFERENCE_MIN_BYTES
            and budget is not None
            and padded_bytes <= budget
        )
    )


def declare(name: str, ready: bool, reason: str) -> None:
    """Declare a cache type by its ``module.qualname`` (matched along the class's MRO)."""
    _REGISTRY[name] = ReferenceSupport(ready, reason)


def _names(cache: Any) -> list[str]:
    return [f"{k.__module__}.{k.__qualname__}" for k in type(cache).__mro__]


def support_of(cache: Any) -> ReferenceSupport:
    """The declaration of the nearest declared class in ``cache``'s MRO; an undeclared type is not ready."""
    for name in _names(cache):
        if name in _REGISTRY:
            return _REGISTRY[name]
    return ReferenceSupport(
        False, f"{type(cache).__qualname__} has no reference-snapshot declaration"
    )


def census(caches: list[Any]) -> dict[str, dict]:
    """``{type: {count, ready, reason}}`` of a row's caches: what a reference snapshot of it would and would not cover."""
    out: dict[str, dict] = {}
    for c in caches:
        s = support_of(c)
        e = out.setdefault(
            type(c).__name__, {"count": 0, "ready": s.ready, "reason": s.reason}
        )
        e["count"] += 1
    return out


def all_ready(caches: list[Any]) -> bool:
    return bool(caches) and all(support_of(c).ready for c in caches)


# arrays that grow with the token count along axis 2 (K/V buffers with a capacity): sealed to ``[..., :n, :]``
_KV_ATTRS = ("keys", "values")


def snapshot(cache: Any, n: int) -> Any | None:
    """A reference snapshot of ``cache`` at ``n`` tokens, or None when its type is not ready (the caller takes the copying path).

    The result is the same type with every array attribute aliased (no copy, no new graph node) and ``offset`` set to ``n``; it holds the
    buffers alive but does not slice them, so appends to the live cache still update them in place until ``seal``."""
    if not support_of(cache).ready:
        return None
    split = getattr(cache, "split_view", None)
    if split is not None and split() is not None:
        # rows still in the decode tail: the row rewrites that buffer after it merges them, so an alias would change
        return None
    cls: Any = type(cache)
    out = cls.__new__(cls)
    out.__dict__.update(
        {k: (list(v) if isinstance(v, list) else v) for k, v in cache.__dict__.items()}
    )
    if hasattr(cache, "offset"):
        out.offset = int(n)
    return out


def seal(snap: Any, n: int) -> Any:
    """Take the ``n``-token views of a snapshot's buffers: call it when the row has finished and nothing appends any more."""
    for attr in _KV_ATTRS:
        arr = getattr(snap, attr, None)
        if arr is not None and getattr(arr, "ndim", 0) >= 3 and arr.shape[-2] > n:
            setattr(snap, attr, arr[..., :n, :])
    if hasattr(snap, "offset"):
        snap.offset = int(n)
    return snap


def deep_copy_metadata(snap: Any) -> Any:
    """A snapshot with its Python metadata copied (arrays stay aliased): for a second consumer of the same buffers."""
    return copy.copy(snap)


def _declare_known() -> None:
    declare(
        "mlx_vlm.models.cache.KVCache",
        True,
        "K/V buffers are appended in place and grow by concatenation; sealed to [:n] at row end",
    )
    declare(
        "mlx_vlm.models.cache.ArraysCache",
        True,
        "recurrent state arrays are replaced, never mutated: the alias keeps the value at capture",
    )
    for name, why in (
        (
            "mlx_vlm.models.cache.RotatingKVCache",
            "a ring: positions are overwritten in place, so an alias would see later tokens",
        ),
        (
            "mlx_vlm.models.cache.QuantizedKVCache",
            "packed K/V with scales: the alias needs the same seal over three arrays",
        ),
        (
            "mlx_vlm.models.cache.CacheList",
            "a composite: needs per-member declarations",
        ),
        (
            "mlx_vlm.models.cache.BatchKVCache",
            "batched rows: a row's checkpoint is extracted through ``extract``, which copies",
        ),
        ("mlx_vlm.models.cache.BatchRotatingKVCache", "a ring: see RotatingKVCache"),
    ):
        declare(name, False, why)


_declare_known()
