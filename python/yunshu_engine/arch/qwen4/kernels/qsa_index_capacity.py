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
"""

from __future__ import annotations

import inspect
import logging

import mlx.core as mx

from yunshu_engine.kernels import install_registry
from yunshu_engine.kernels.patching import PatchSet

logger = logging.getLogger(__name__)

index_step = 8192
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


def trim(self, n):
    """Upstream's trim with the raw indexer lowered in place and whole pooled blocks kept."""
    n = min(self.offset, n)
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
    for name, value in (
        ("_index_keys", None),
        ("_index_position_ids", None),
        ("_index_offset", 0),
        ("_index_managed", False),
        ("index_keys", property(_index_keys_get, _index_keys_set)),
        ("index_position_ids", property(_index_positions_get, _index_positions_set)),
        ("update_indexer", update_indexer),
        ("trim", trim),
    ):
        _PATCHES.setattr(cls, name, value)


def uninstall() -> None:
    """Put back upstream's concatenating indexer (live caches built meanwhile keep their buffers: do not mix)."""
    _PATCHES.restore()


install_registry.register(
    "arch.qwen4.kernels.qsa_index_capacity", uninstall, patches=_PATCHES
)
