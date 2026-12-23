# Upstream (patches): Blaizzy/mlx-vlm (MIT) mlx_vlm/models/qwen4_exp/language.py QSAKVCache.update_indexer (see vendor.json)
# Derived from (Apache-2.0): jundot/omlx omlx/patches/mlx_vlm_qwen4_exp_compat/vendor/mlx_vlm/models/qwen4_exp/language.py
# (_QSAIndexerCache: capacity-backed raw indexer keys / positions); THIRD_PARTY_NOTICES.md.
"""Capacity-managed storage of the QSA indexer's raw keys and positions.

Upstream ``QSAKVCache.update_indexer`` appends with ``mx.concatenate`` every step: at a 128K context each of the ten QSA
layers copied its whole key history (169,728 x 128 bf16) and its int64 positions every decoded token, about 14 ms of copy
kernels per token. Here the keys and positions live in backing buffers that grow in steps of ``index_step`` tokens; an
update writes the new rows in place and ``index_keys`` / ``index_position_ids`` return ``[:offset]`` views (the way the
K/V cache already works), so the values every reader sees are bit-equal to the concatenation's.

* The setters adopt an external array (an APC restore, ``state`` assignment, ``filter``): its length is the logical length,
  and the next append grows into a fresh buffer, once.
* ``trim`` lowers the logical length in place (a rollback must not turn the buffer into an adopted view that the next
  append would copy) and keeps the completed pooled blocks that are still whole: block ``j`` pools tokens
  ``ratio * j .. ratio * j + ratio - 1`` of unchanged rows, so the retained prefix is exact.
* Snapshots (``state``, APC clone) read the properties, so they hold logical lengths only, never the capacity.

Two-segment K / V (decode at long context). MLX cannot donate a buffer that an in-flight step still reads, so with
cross-step pipelining every decode step's ``slice_update`` of the K / V buffers copied them whole (about 3.5 GB per token
across ten layers at 128K). Past ``seg_min`` tokens a decode-sized update (``update_segments``, at most ``seg_rows_max``
rows) therefore writes into a small ``seg_tail``-row tail buffer and leaves the prefix buffer untouched; the tail merges
into a new prefix buffer once it fills (one full copy per ``seg_tail`` tokens). ``update_segments`` returns
``SegmentedKV`` pairs that the strided sparse kernel reads through both pointers; every other reader (``keys`` /
``values``, ``state``, ``update_and_fetch``, ``trim``) sees the logical contiguous rows: reading ``keys`` merges first.
``kv_buffers`` lists the arrays to evaluate without merging.
"""

from __future__ import annotations

import inspect
import logging
import sys

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.kernels import gpu_probe, install_registry
from yunshu_engine.kernels.patching import PatchSet

_C_QSA_INDEX_CAPACITY_PAIR_UNREADABLE = engagement.cheap(
    "qsa.index_capacity.pair_unreadable"
)
_C_QSA_INDEX_CAPACITY_MERGES = engagement.cheap("qsa.index_capacity.merges")

logger = logging.getLogger(__name__)

index_step = 8192
seg_min = 4096  # offsets below this keep the one-buffer cache (dense attention is still possible there)
seg_tail = 1024
seg_rows_max = 8
EXPECTED_SIGNATURE = ("self", "keys", "position_ids")
_PATCHES = PatchSet()


def _language():
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    language = qwen4_first_module("language")
    if language is None:
        raise RuntimeError("the installed mlx-vlm has no Qwen4 language module")
    return language


def _index_keys_get(self):
    if self._index_keys is None:
        return None
    return self._index_keys[:, : self._index_offset]


def _index_keys_set(self, value):
    self._index_keys = value
    self._index_offset = 0 if value is None else int(value.shape[1])
    self._index_managed = False


def _index_positions_get(self):
    if self._index_position_ids is None:
        return None
    return self._index_position_ids[..., : self._index_offset]


def _index_positions_set(self, value):
    self._index_position_ids = value
    self._index_managed = False


def _capacity(needed: int) -> int:
    return ((needed + index_step - 1) // index_step) * index_step


def _ensure_capacity(self, keys, position_ids, needed: int) -> None:
    current = 0
    if self._index_keys is not None:
        current = min(
            int(self._index_keys.shape[1]), int(self._index_position_ids.shape[-1])
        )
    if needed <= current and self._index_managed:
        return  # an adopted array is the caller's: never written into
    capacity = _capacity(needed)
    new_keys = mx.zeros((keys.shape[0], capacity, keys.shape[-1]), dtype=keys.dtype)
    shape: tuple[int, ...]
    if position_ids.ndim == 3:
        shape = (position_ids.shape[0], position_ids.shape[1], capacity)
    else:
        shape = (position_ids.shape[0], capacity)
    new_positions = mx.zeros(shape, dtype=position_ids.dtype)
    used = self._index_offset
    if self._index_keys is not None and used:
        new_keys[:, :used] = self._index_keys[:, :used]
        new_positions[..., :used] = self._index_position_ids[..., :used]
    self._index_keys = new_keys
    self._index_position_ids = new_positions
    self._index_managed = True


def update_indexer(self, keys, position_ids):
    """Append ``keys`` / ``position_ids`` in place; returns the logical views."""
    if keys.ndim != 3 or position_ids.ndim not in {2, 3}:
        raise ValueError("QSA index updates require [B,S,D] keys and positions")
    length = int(keys.shape[1])
    if position_ids.shape[-1] != length:
        raise ValueError("QSA index update keys and positions are misaligned")
    held = self._index_position_ids
    if held is not None:
        if held.ndim == 3 and position_ids.ndim == 2:
            position_ids = mx.broadcast_to(
                position_ids[None], (held.shape[0], *position_ids.shape)
            )
        elif held.ndim == 2 and position_ids.ndim == 3:
            # MRoPE promotion: collapse to the logical prefix so the growth below allocates a 3-D buffer
            old = held[..., : self._index_offset]
            self._index_position_ids = mx.broadcast_to(
                old[None], (position_ids.shape[0], *old.shape)
            )
            self._index_keys = self._index_keys[:, : self._index_offset]
            self._index_managed = False
        elif held.ndim != position_ids.ndim:
            raise ValueError("QSA position rank changed incompatibly")
    offset = self._index_offset
    end = offset + length
    _ensure_capacity(self, keys, position_ids, end)
    self._index_keys[:, offset:end] = keys
    self._index_position_ids[..., offset:end] = position_ids
    self._index_offset = end
    return self.index_keys, self.index_position_ids


class SegmentedKV:
    """A prefix and a tail of one cache's K (or V) rows, logically their concatenation along the sequence axis."""

    __slots__ = ("prefix", "tail")
    ndim = 4

    def __init__(self, prefix, tail):
        self.prefix = prefix
        self.tail = tail

    @property
    def shape(self):
        return (
            *self.tail.shape[:2],
            self.prefix.shape[2] + self.tail.shape[2],
            self.tail.shape[3],
        )

    @property
    def dtype(self):
        return self.tail.dtype

    def dense(self):
        return mx.concatenate([self.prefix, self.tail], axis=2)


def _pair_readable(cache) -> bool:
    """The attention ``cache``'s model calls goes through the dispatcher that reads ``SegmentedKV`` (a module attribute
    that an uninstall puts back to upstream's, which takes arrays only)."""
    from yunshu_engine.arch.qwen4.kernels import qsa_decode_strided

    for cls in type(cache).__mro__:
        dispatch = getattr(
            sys.modules.get(cls.__module__), "dispatch_qsa_attention", None
        )
        if dispatch is not None:
            return qsa_decode_strided.reads_segments(dispatch)
    return False


def _kv_get(self):
    if self._seg_t:
        _seg_merge(self)
    return self._k


def _kv_set(self, value):
    self._k = value
    self._seg_t = 0


def _vv_get(self):
    if self._seg_t:
        _seg_merge(self)
    return self._v


def _vv_set(self, value):
    self._v = value
    self._seg_t = 0


def _seg_merge(self) -> None:
    """Fold the tail into a new prefix buffer: the logical rows become one contiguous buffer (the prefix is no longer shared)."""
    t = self._seg_t
    prefix = self.offset - t
    _C_QSA_INDEX_CAPACITY_MERGES[0] += 1
    self._k = mx.concatenate([self._k[..., :prefix, :], self._tk[..., :t, :]], axis=2)
    self._v = mx.concatenate([self._v[..., :prefix, :], self._tv[..., :t, :]], axis=2)
    self._seg_t = 0


def update_segments(self, keys, values):
    """Append an update to the tail; ``(SegmentedKV, SegmentedKV)``, or None when the cache must be used whole.

    A decode-sized update (at most ``seg_rows_max`` rows) fills the ``seg_tail`` tail and merges when it is full."""
    k = self._k
    n = int(keys.shape[2])
    if (
        # one decision for the group: a two-part K / V is only for the strided kernels and their dispatcher, which a
        # threadgroup-capped GPU (M1, M2) does not install (qsa_decode_strided.install); upstream's takes arrays
        gpu_probe.caps().threadgroup_capped
        or k is None
        or self._v is None
        or isinstance(self.offset, mx.array)
        or n > seg_rows_max
        or int(self.offset) < seg_min
        or k.shape[0] != 1
        or getattr(self, "left_padding", None) is not None
    ):
        return None
    if not _pair_readable(self):
        _C_QSA_INDEX_CAPACITY_PAIR_UNREADABLE[0] += 1
        return None
    if self._seg_t + n > seg_tail and self._seg_t:
        _seg_merge(self)
    tail = self._tk
    if tail is None or tail.shape[:2] != k.shape[:2] or tail.dtype != k.dtype:
        self._tk = mx.zeros((*k.shape[:2], max(seg_tail, n), k.shape[3]), dtype=k.dtype)
        self._tv = mx.zeros(
            (*k.shape[:2], max(seg_tail, n), self._v.shape[3]), dtype=self._v.dtype
        )
    t = self._seg_t
    self._tk[..., t : t + n, :] = keys
    self._tv[..., t : t + n, :] = values
    self._seg_t = t + n
    self.offset = int(self.offset) + n
    prefix = self.offset - self._seg_t
    return (
        SegmentedKV(self._k[..., :prefix, :], self._tk[..., : self._seg_t, :]),
        SegmentedKV(self._v[..., :prefix, :], self._tv[..., : self._seg_t, :]),
    )


def split_view(self):
    """``(K prefix, V prefix, K tail, V tail, tail rows)`` of a cache in two segments (``tail rows`` may be 0), or None for a
    cache that is one buffer. No copy, no merge."""
    if self._k is None or self._v is None:
        return None
    if not self._seg_t:
        return None
    t = self._seg_t
    prefix = int(self.offset) - t
    tk = None if self._tk is None else self._tk[..., :t, :]
    tv = None if self._tv is None else self._tv[..., :t, :]
    return self._k[..., :prefix, :], self._v[..., :prefix, :], tk, tv, t


def kv_rows(self, start: int, end: int):
    """Rows ``[start, end)`` of K and V (each ``[1, H, end - start, D]``), read from the segment that holds them: a window
    inside the tail never touches (or merges with) the prefix."""
    prefix = int(self.offset) - self._seg_t
    if self._seg_t and start >= prefix:
        a, b = start - prefix, end - prefix
        return self._tk[..., a:b, :], self._tv[..., a:b, :]
    if self._seg_t and end > prefix:
        return self.keys[..., start:end, :], self.values[..., start:end, :]
    return self._k[..., start:end, :], self._v[..., start:end, :]


def _nbytes_get(self) -> int:
    """Upstream's size (K, V and the indexer arrays), counting a tail's rows without merging them."""
    if self._k is None:
        size = 0
    else:
        size = int(self._k.nbytes) + int(self._v.nbytes)
        if self._seg_t:
            size += int(self._tk[..., : self._seg_t, :].nbytes) + int(
                self._tv[..., : self._seg_t, :].nbytes
            )
    if self._index_keys is not None:
        size += int(self.index_keys.nbytes) + int(self.index_position_ids.nbytes)
    if self.index_block_keys is not None:
        size += int(self.index_block_keys.nbytes)
    return size


def kv_nbytes(self) -> int:
    """Bytes of the logical K / V rows (``offset`` rows of each), read from shapes, never merging."""
    k = self._k
    if k is None or self._v is None:
        return 0
    rows = max(1, int(k.shape[2]))
    per_row = (int(k.nbytes) + int(self._v.nbytes)) / rows
    return int(per_row * int(self.offset))


def kv_buffers(self) -> list:
    """The K / V arrays a step must evaluate, tail included, without merging (empty for an empty cache)."""
    if self._k is None or self._v is None:
        return []
    out = [self._k, self._v]
    if self._seg_t:
        out += [self._tk, self._tv]
    return out


def flag_head_segments(caches) -> list:
    """Mark a row's MTP-head caches for the segmented-first append (SPEC-27 lever f).

    The head lane trims its caches to the landed position every step (``_sync``), and
    ``KVCache.trim`` lowers the CAPACITY to the logical length — so without this, every
    one-token draft append found capacity == offset and re-copied the whole cache
    (concatenate(whole + 256), keys and values: 33.6-67.1 MB per step at 64K ctx in the
    12-13 trace). A flagged cache takes ``update_segments``' tail first inside
    ``update_and_fetch`` — in-place tail writes, O(1) tail trims (commit-on-accept), the
    strided sparse kernel reading SegmentedKV through both pointers — and falls back to
    the untouched merge+base path on every decline. Callers: ``FlashNextHead.make_cache``
    and, through ``FlashNextHead.flag_restored`` (the head seam — round_driver itself carries
    no family import), the driver's APC warm-restore path (restored caches are fresh objects)."""
    for c in caches or ():
        if c is not None:
            c._qwen4_head_segments = True  # type: ignore[attr-defined]
    return list(caches)


def update_and_fetch(self, keys, values):
    if getattr(self, "_qwen4_head_segments", False):
        # The MTP head's caches (SPEC-27 lever f): the head lane trims to the landed
        # position every step (``_sync``), and KVCache.trim lowers the CAPACITY to the
        # logical length — so the next one-token append always found capacity == offset
        # and took the growth branch: concatenate(whole cache + 256 slots), keys and
        # values, every draft step (the 12-13 trace: 34 big concatenates over 17 head
        # steps at 64K ctx, 33.6-67.1 MB each). A flagged cache takes the segmented
        # tail first instead — the append writes into the small tail buffer in place,
        # the strided sparse kernel reads SegmentedKV through both pointers, and the
        # patched trim cuts the tail's entries in O(1) (commit-on-accept). Every decline
        # (offset < seg_min, a window wider than seg_rows_max, left padding, an array
        # offset) falls through to the untouched merge+base path below. Only the caches
        # yunshu builds for the head carry the flag; main-layer, generic and upstream
        # caches keep the exact call path they have today.
        got = update_segments(self, keys, values)
        if got is not None:
            return got
    if self._seg_t:
        _seg_merge(self)
    return _BASE_UPDATE[0](self, keys, values)


_BASE_UPDATE: list = [None]


def trim(self, n):
    """Upstream's trim with the raw indexer lowered in place and whole pooled blocks kept."""
    n = min(self.offset, n)
    if self._seg_t:
        if n <= self._seg_t:
            self._seg_t -= n
        else:
            _seg_merge(self)
    _language().KVCache.trim(self, n)
    if self._index_keys is not None:
        self._index_offset = min(self._index_offset, self.offset)
        if not self._index_managed:
            # an adopted array belongs to its owner: re-adopt the shorter views (upstream's trim did the same)
            self._index_keys = self._index_keys[:, : self._index_offset]
            self._index_position_ids = self._index_position_ids[
                ..., : self._index_offset
            ]
    blocks, ratio = self.index_block_keys, self.index_block_ratio
    if blocks is not None and ratio:
        keep = self._index_offset // ratio
        if keep < int(blocks.shape[2]):
            self.index_block_keys = blocks[:, :, :keep]
    return n


def install() -> None:
    """Install the capacity-backed indexer on ``QSAKVCache`` (idempotent); raises if upstream's class is not the one
    this was written against."""
    cls = _language().QSAKVCache
    current = cls.__dict__.get("update_indexer")
    if current is None:
        raise RuntimeError(
            "QSAKVCache has no update_indexer of its own: review kernels/qsa_index_capacity.py"
        )
    if getattr(current, "_yunshu_index_capacity", False):
        return
    names = tuple(inspect.signature(current).parameters)
    if names != EXPECTED_SIGNATURE:
        raise RuntimeError(
            f"QSAKVCache.update_indexer is {names}, patched as {EXPECTED_SIGNATURE}: "
            "review kernels/qsa_index_capacity.py against the new upstream source (just vendor-check)"
        )
    update_indexer._yunshu_index_capacity = True  # type: ignore[attr-defined]
    _BASE_UPDATE[0] = cls.update_and_fetch
    for name, value in (
        ("_index_keys", None),
        ("_index_position_ids", None),
        ("_index_offset", 0),
        ("_index_managed", False),
        ("index_keys", property(_index_keys_get, _index_keys_set)),
        ("index_position_ids", property(_index_positions_get, _index_positions_set)),
        ("update_indexer", update_indexer),
        ("trim", trim),
        ("_k", None),
        ("_v", None),
        ("_tk", None),
        ("_tv", None),
        ("_seg_t", 0),
        ("split_view", split_view),
        ("kv_nbytes", kv_nbytes),
        ("kv_rows", kv_rows),
        ("nbytes", property(_nbytes_get)),
        ("keys", property(_kv_get, _kv_set)),
        ("values", property(_vv_get, _vv_set)),
        ("update_segments", update_segments),
        ("kv_buffers", kv_buffers),
        ("update_and_fetch", update_and_fetch),
    ):
        _PATCHES.setattr(cls, name, value)


def uninstall() -> None:
    """Put back upstream's concatenating indexer (live caches built meanwhile keep their buffers: do not mix)."""
    _PATCHES.restore()


install_registry.register(
    "arch.qwen4.kernels.qsa_index_capacity", uninstall, patches=_PATCHES
)
