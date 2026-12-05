"""Executable KV compressor block (MODM M-6, kv kind ``compressed``; DeepSeek-V4 ``compress_ratios``).

Every group of ``ratio`` consecutive tokens is pooled into ONE cached entry (softmax-gated sum of the group's
``wkv`` projections, RMS-normed, rotated at the group index). The decode forward calls the block with the step's
hidden rows; it keeps each row's *tail* (the tokens of the unfinished group, kv and gate projections), emits one
entry whenever a group completes, writes the entries to the row's slot (``cache.k[index][slot, 0, p, :]``, one head,
key == value) and returns ``(entries, tails)`` for the attention to read.

Chunk invariance: the entries do not depend on how the tokens arrive (one at a time, in windows, all at once). The
overlapped variant (ratio 4) pools group ``g`` together with the second half of group ``g - 1``; the block keeps the
previous group for that, so a one-token-at-a-time decode gives the entries a one-shot prompt gives. (The upstream
``Compressor`` with a ``PoolingCache`` drops that overlap across calls, so its token-by-token decode differs from its
prompt pass at ratio 4; this block follows the prompt pass.) Each row is computed alone, so a row's bits do not depend
on the other rows of the step.

Invariance: NOT span-invariant (SCOPE P-2.1-dsv4-compress): a compressor reads group boundaries, so prefill alignment
must treat this block as non-split-invariant (``plan.split_invariant`` is already False for it).

A row that does not start at position 0 must be seeded with ``adopt`` before its first decode step.
"""

from __future__ import annotations

import importlib
from typing import Any, cast

import mlx.core as mx

from .protocol import Invariance, KVSpec
from .registry import register


def _ratio(cfg: Any, index: int) -> int:
    ratios = (
        cfg.get("compress_ratios")
        if isinstance(cfg, dict)
        else getattr(cfg, "compress_ratios", None)
    )
    return int(cast(Any, ratios)[index])


class _Row:
    """One row's compressor state."""

    def __init__(self) -> None:
        self.tokens = 0  # positions consumed
        self.n_pooled = 0
        self.tail_kv: mx.array | None = None  # [1, rem, D1]
        self.tail_gate: mx.array | None = None
        self.prev_kv: mx.array | None = (
            None  # last full group [1, R, D1] (overlap only)
        )
        self.prev_gate: mx.array | None = None
        self.pooled: list[mx.array] = []  # entries when no slot cache is given


class KVCompressor:
    kind = "compressed"
    invariance = Invariance(False)

    def __init__(self, comp: Any, ratio: int, index: int) -> None:
        self.comp = comp
        self.ratio = int(ratio)
        self.index = int(index)
        self.head_dim = int(comp.head_dim)
        self.overlap = bool(getattr(comp, "overlap", self.ratio == 4))
        mod = importlib.import_module(type(comp).__module__)
        self._pool = (
            mod._overlap_compress_kv if self.overlap else mod._simple_compress_kv
        )
        self.rows: dict[int, _Row] = {}

    @classmethod
    def bind(cls, module: Any, cfg: Any, index: int = 0) -> KVCompressor:
        """``module``: the compressor itself or an attention module that owns one (``.compressor``)."""
        comp = getattr(module, "compressor", module)
        ratio = _ratio(cfg, index)
        if ratio <= 0 or int(getattr(comp, "compress_ratio", ratio)) != ratio:
            raise ValueError(
                f"layer {index}: compress ratio {ratio} does not match the module"
            )
        return cls(comp, ratio, index)

    def kv_spec(self) -> KVSpec:
        return KVSpec("compressed", 1, self.head_dim, compress_ratio=self.ratio)

    def reset(self, slot: int) -> None:
        self.rows.pop(int(slot), None)

    def adopt(self, slot: int, pool_cache: Any, tokens: int) -> None:
        """Seed a row from a prefilled ``PoolingCache`` (one row) that consumed ``tokens`` positions. The previous
        group of the overlap is not in that cache, so a ratio-4 row seeded mid-stream starts its next group without it
        unless ``tokens`` is a multiple of the ratio and the caller passes none: seed at position 0 or accept that."""
        row = _Row()
        row.tokens = int(tokens)
        rem = int(pool_cache.remainder)
        if rem:
            row.tail_kv = pool_cache.buf_kv[:1, :rem]
            row.tail_gate = pool_cache.buf_gate[:1, :rem]
        row.n_pooled = int(pool_cache.offset)
        if pool_cache.pooled is not None:
            row.pooled = [pool_cache.pooled[:1]]
        self.rows[int(slot)] = row

    def _entries(self, row: _Row, kv: mx.array, gate: mx.array) -> mx.array | None:
        """Consume ``kv``/``gate`` [1, L, D1]; return new entries [1, n, head_dim] (None when no group completes)."""
        R, comp = self.ratio, self.comp
        if row.tail_kv is not None:
            kv = mx.concatenate([row.tail_kv, kv], axis=1)
            gate = mx.concatenate([cast(mx.array, row.tail_gate), gate], axis=1)
        usable = (kv.shape[1] // R) * R
        row.tail_kv = kv[:, usable:] if usable < kv.shape[1] else None
        row.tail_gate = gate[:, usable:] if usable < kv.shape[1] else None
        if usable == 0:
            return None
        g_kv = mx.unflatten(kv[:, :usable], 1, (-1, R))
        g_gate = mx.unflatten(gate[:, :usable], 1, (-1, R))
        dropped = False
        if self.overlap:
            if row.prev_kv is not None:
                # group g pools with the second half of group g-1: run the previous group through and drop its entry
                g_kv = mx.concatenate([row.prev_kv[:, None], g_kv], axis=1)
                g_gate = mx.concatenate(
                    [cast(mx.array, row.prev_gate)[:, None], g_gate], axis=1
                )
                dropped = True
            row.prev_kv, row.prev_gate = g_kv[:, -1], g_gate[:, -1]
        out = self._pool(g_kv, g_gate, comp.ape, self.head_dim)
        if dropped:
            out = out[:, 1:]
        out = comp.norm(out)
        return cast(
            mx.array, comp.rope(out[:, None], offset=row.n_pooled * R).squeeze(1)
        )

    def __call__(self, x, spans, lane, cache):
        """``x`` [B*T, D]; returns ``(entries, tails)``: per row ``[n_pooled, head_dim]`` and the pending tail
        ``[rem, D1]`` (None when empty)."""
        B, T = len(spans.slots), int(spans.T)
        kv_all = lane(self.comp.wkv, x)
        gate_all = lane(self.comp.wgate, x)
        entries, tails = [], []
        for b in range(B):
            slot = int(spans.slots[b])
            n0 = int(spans.n0[b])
            row = self.rows.get(slot)
            if row is None or n0 == 0:
                if n0 != 0:
                    raise RuntimeError(
                        f"compressor slot {slot} at position {n0} was never seeded (adopt)"
                    )
                row = self.rows[slot] = _Row()
            elif row.tokens != n0:
                raise RuntimeError(
                    f"compressor slot {slot}: state at {row.tokens}, step starts at {n0}"
                )
            kv = kv_all[b * T : (b + 1) * T][None]
            gate = gate_all[b * T : (b + 1) * T][None]
            new = self._entries(row, kv, gate)
            row.tokens += T
            if new is not None:
                m = int(new.shape[1])
                if cache is not None:
                    cache._buf(self.index, new[:, None])
                    cache.k[self.index][slot, 0, row.n_pooled : row.n_pooled + m, :] = (
                        new[0]
                    )
                    cache.v[self.index][slot, 0, row.n_pooled : row.n_pooled + m, :] = (
                        new[0]
                    )
                else:
                    row.pooled.append(new)
                row.n_pooled += m
            if cache is not None:
                have = cache.k[self.index]
                ent = have[slot, 0, : row.n_pooled, :] if have is not None else None
            else:
                ent = mx.concatenate(row.pooled, axis=1)[0] if row.pooled else None
            entries.append(ent)
            tails.append(None if row.tail_kv is None else row.tail_kv[0])
        return entries, tails


register("kv", KVCompressor)
