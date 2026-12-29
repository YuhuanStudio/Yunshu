"""Decoding rows in shared slot buffers: one launch per layer for every row.

The round driver's decode step used to run each row's attention and GDN
recurrence as its own call per layer. Here the decoding rows share

- **attention KV** in slot buffers ``[S, HKV, CAP, D]`` per attention layer
  (row ``b`` owns slot ``slots[b]``, keys ``0 .. n - 1``): one scatter writes
  every row's new keys, one ragged-attention launch reads them;
- **GDN state** as batch arrays ``[B, Hv, Dv, Dk]`` / ``[B, K - 1, C]`` per
  layer, in decode-set order: ``gdn_rows`` advances every row with its own
  window length, and its output *is* the next step's input (no gather).

A step runs the rows' windows (the pending token plus drafts, ``w_b`` tokens)
right-padded to ``T = max w_b`` tokens: every weight-bearing op sees ``B * T``
rows (the lane matmuls are flat in the row count up to 128 rows), padded
positions carry a copy of the row's last token and are never read — they
write keys past the row's length, and the recurrence skips them.

Per-row arithmetic does not depend on the other rows or on ``T``: projections
are row-invariant lane matmuls, attention is the ragged kernel whose token
bits do not depend on the window length or on what shares the launch, the
recurrence is the upstream step kernel per (row, head, value dim). A row keeps
its first ``used`` window positions; KV needs only its length set, the GDN
state / conv window continue from the position ``used`` (``commit``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import mlx.core as mx
import numpy as np

from .. import engagement, fallbacks
from ..blocks import attn_chain
from ..blocks.kv import _scatter_rows, write_int8_rows
from ..kernels import ragged_attention as ra

CAP_STEP = 512  # key capacity granularity (a multiple of the tile's 64)
MAX_WINDOW = 8  # the tile kernel's token window
IDLE_GROWTH_BYTES = 1 << 30  # most idle KV a pool growth may add once slots are large
# most keys a slot buffer grows by at once (tree_verify.DECODE_STEP_CAP's headroom)
DECODE_GROWTH = 2048


def _round_cap(n: int) -> int:
    return -(-max(int(n), 1) // CAP_STEP) * CAP_STEP


class Slots:
    """KV buffers of ``n_layers`` layers ``[S, HKV, CAP, D]`` sharing one slot
    pool (layers without keys keep ``None``).

    ``kv_format="int8"``: the buffers hold int8 codes and ``ks`` / ``vs`` fp16 scales per
    (slot, KV head, token, 32-dim group) ``[S, HKV, CAP, D/32]`` (ragged_attention.quantize_kv_pair);
    rows are quantized once on write, the kernel reads codes + scales directly."""

    def __init__(self, n_layers: int, kv_format: str = "bf16"):
        if kv_format not in ("bf16", "int8"):
            raise ValueError(f"Slots: unknown kv_format {kv_format!r}")
        self.kv_format = kv_format
        self.k: list[mx.array | None] = [None] * n_layers
        self.v: list[mx.array | None] = [None] * n_layers
        self.ks: list[mx.array | None] = [None] * n_layers  # int8 only: key scales
        self.vs: list[mx.array | None] = [None] * n_layers  # int8 only: value scales
        self.S = 0
        self.cap = 0
        self.free: list[int] = []

    @property
    def int8(self) -> bool:
        return self.kv_format == "int8"

    def alloc(self) -> int:
        # a row takes a slot of the ragged per-row-length KV (once per row)
        engagement.count("ragged_kv")
        if not self.free:
            # doubling while buffers are small; once a slot is large (every slot is as long as the longest row)
            # a quarter of the pool, at least one slot, so R joins copy O(R) slots in total, not O(R^2). The slots
            # a join does not take sit idle, so the extra is also capped by bytes (IDLE_GROWTH_BYTES): slots of
            # 1 GiB or more grow one at a time, as before
            if self.cap > 4096:
                extra = max(1, self.S // 4)
                per = self.slot_bytes()
                # one of them is taken now
                extra = max(1, min(extra, IDLE_GROWTH_BYTES // per + 1)) if per else 1
                S2 = self.S + extra
            else:
                S2 = max(1, self.S * 2)
            self._resize(S2, self.cap)
            self.free = list(range(self.S, S2))[::-1]
            self.S = S2
        return self.free.pop()

    def slot_bytes(self) -> int:
        """Bytes one slot holds across every layer's buffers (0 before any layer has keys)."""
        return sum(
            a.nbytes // a.shape[0]
            for buf in (self.k, self.v, self.ks, self.vs)
            for a in buf
            if a is not None and a.shape[0]
        )

    def idle_bytes(self) -> int:
        """KV the pool holds for slots no row has (visible to the ledger through the live memory reading)."""
        return len(self.free) * self.slot_bytes()

    def release(self, slot: int) -> None:
        self.free.append(int(slot))

    def _resize(self, S2: int, cap2: int) -> None:
        for buf in (self.k, self.v, self.ks, self.vs):
            for i, a in enumerate(buf):
                if a is None:
                    continue
                grown = mx.pad(
                    a, [(0, S2 - a.shape[0]), (0, 0), (0, cap2 - a.shape[2]), (0, 0)]
                )
                mx.eval(grown)  # one layer's copy at a time
                buf[i] = grown
        self.cap = cap2

    def reserve(self, keys: int) -> None:
        """Room for ``keys`` keys per slot."""
        if keys > self.cap:
            # growth is a quarter of the capacity up to DECODE_GROWTH keys: a 32K row asks for 2K more keys,
            # not 8K (a 25% jump left ~0.5 GiB of unused KV per 32K row, and the pooled buffer of a finished
            # row kept it)
            grow = min(max(self.cap // 4, CAP_STEP), DECODE_GROWTH)
            self._resize(self.S, _round_cap(max(keys, self.cap + grow)))

    def _buf(self, i: int, like: mx.array) -> None:
        if self.k[i] is None:
            shape = (self.S, like.shape[1], self.cap, like.shape[-1])
            if self.int8:
                scale_shape = (*shape[:-1], shape[-1] // ra.GROUP)
                self.k[i] = mx.zeros(shape, mx.int8)
                self.v[i] = mx.zeros(shape, mx.int8)
                self.ks[i] = mx.zeros(scale_shape, mx.float16)
                self.vs[i] = mx.zeros(scale_shape, mx.float16)
            else:
                self.k[i] = mx.zeros(shape, like.dtype)
                self.v[i] = mx.zeros(shape, like.dtype)

    def write_prefix(self, i: int, slot: int, k: mx.array, v: mx.array, n: int):
        """Store a row's first ``n`` keys (``k``, ``v`` [1, HKV, >= n, D], bf16): quantized
        here once when the format is int8."""
        self._buf(i, k)
        # _buf allocated this layer's buffers (codes + scales when int8)
        k_buf, v_buf = self.k[i], self.v[i]
        assert k_buf is not None and v_buf is not None
        if self.int8:
            kq, ks, vq, vs = ra.quantize_kv_pair(k[:, :, :n, :], v[:, :, :n, :])
            ks_buf, vs_buf = self.ks[i], self.vs[i]
            assert ks_buf is not None and vs_buf is not None
            k_buf[slot, :, :n, :] = kq[0]
            v_buf[slot, :, :n, :] = vq[0]
            ks_buf[slot, :, :n, :] = ks[0]
            vs_buf[slot, :, :n, :] = vs[0]
            return
        k_buf[slot, :, :n, :] = k[0, :, :n, :]
        v_buf[slot, :, :n, :] = v[0, :, :n, :]

    def settle_layer(self, i: int) -> None:
        """Evaluate layer ``i``'s buffers now. A join writes every layer lazily; evaluating them together keeps every
        row's bf16 cache (and, when int8, every layer's quantize outputs) alive until the last write has run, so the join
        peaks at the row cache + the pool + a pool-sized transient. Evaluated per layer, the caller can drop a layer's row
        cache as soon as it is stored."""
        mx.eval(
            *[
                a
                for a in (self.k[i], self.v[i], self.ks[i], self.vs[i])
                if a is not None
            ]
        )

    def write_codes(self, i: int, slot: int, c: Any, n: int) -> None:
        """Store a row's first ``n`` keys from an int8 row cache (codes + scales) as they are."""
        if not self.int8:
            raise ValueError("Slots: int8 row cache in a bf16 slot pool")
        self._buf(i, c.keys)
        for buf, src in (
            (self.k, c.keys),
            (self.v, c.values),
            (self.ks, c.k_scales),
            (self.vs, c.v_scales),
        ):
            b = buf[i]
            assert b is not None
            b[slot, :, :n, :] = src[0, :, :n, :]

    def read_prefix(self, i: int, slot: int, n: int) -> tuple | None:
        """Detached copies of a slot's first ``n`` keys of layer ``i`` (``[1, HKV, n, D]``): bf16 (k, v) or
        int8 (codes, codes, key scales, value scales). Evaluated here: the slot is reused after the row
        leaves, and a one-slot pool's buffers go to the restore pool."""
        if self.k[i] is None:
            return None
        bufs = (self.k, self.v, self.ks, self.vs) if self.int8 else (self.k, self.v)
        out = tuple(
            mx.contiguous(cast(mx.array, b[i])[slot : slot + 1, :, :n, :]) for b in bufs
        )
        mx.eval(*out)
        return out

    def arrays(self) -> list[mx.array]:
        return [a for a in self.k + self.v + self.ks + self.vs if a is not None]


@dataclass
class KVPlan:
    """Host-built per-step layout of the rows' windows (shared by all layers)."""

    slot_ids: mx.array  # [B] int32
    n0: np.ndarray  # keys already stored per row
    T: int  # window width (rows padded to it)
    positions: mx.array  # [3, B, T]
    lengths: mx.array  # [B] keys visible to the row's last window token
    length_list: tuple
    max_length: int
    slots: list[int]
    index: dict = field(default_factory=dict)  # (H, cap) -> scatter index
    offsets: mx.array | None = (
        None  # dense layer: per-row RoPE offsets, built once per step
    )

    @classmethod
    def make(
        cls, slots: list[int], n0: list[int], T: int, deltas: list[int] | None = None
    ) -> KVPlan:
        """``deltas``: per-row mRoPE offsets added to the window's rotary positions only (a media
        prompt's ``rope_deltas``); keys, lengths and masks stay in cache indices."""
        n = np.asarray(n0, dtype=np.int64)
        shift = n if deltas is None else n + np.asarray(deltas, dtype=np.int64)
        pos = shift[:, None] + np.arange(T)[None, :]
        lengths = n + T
        return cls(
            slot_ids=mx.array(slots, dtype=mx.int32),
            n0=n,
            T=T,
            positions=mx.array(np.broadcast_to(pos, (3, *pos.shape)), dtype=mx.int32),
            lengths=mx.array(lengths, dtype=mx.int32),
            length_list=tuple(int(x) for x in lengths),
            max_length=int(lengths.max()),
            slots=list(slots),
        )

    def scatter_index(self, H: int, cap: int) -> mx.array:
        key = (H, cap)
        hit = self.index.get(key)
        if hit is None:
            s = np.asarray(self.slots, dtype=np.int64)[:, None, None]
            idx = (
                (s * H + np.arange(H)[None, :, None]) * cap
                + self.n0[:, None, None]
                + np.arange(self.T)[None, None, :]
            )
            hit = self.index[key] = mx.array(idx, dtype=mx.int32)
        return hit


class Pack:
    """Rows' windows as ``N = sum(w_b)`` packed tokens (projections, MLP and
    norms run on real tokens only) and as ``[B, T]`` right-padded tokens (the
    sequence mixers). ``pad`` / ``unpad`` convert; identity when every window
    has the same length."""

    def __init__(self, lens: list[int], T: int):
        self.B, self.T = len(lens), T
        self.uniform = all(w == T for w in lens)
        if not self.uniform:
            cum = np.concatenate([[0], np.cumsum(lens)[:-1]])
            pad = cum[:, None] + np.minimum(
                np.arange(T)[None, :], np.asarray(lens)[:, None] - 1
            )
            real = np.arange(T)[None, :] < np.asarray(lens)[:, None]
            self.pad_idx = mx.array(pad.reshape(-1), dtype=mx.int32)
            self.unpad_idx = mx.array(np.flatnonzero(real.reshape(-1)), dtype=mx.int32)

    def pad(self, a: mx.array) -> mx.array:
        """[N, W] -> [B, T, W] (padding repeats each row's last token)."""
        if not self.uniform:
            a = mx.take(a, self.pad_idx, axis=0)
        return a.reshape(self.B, self.T, -1)

    def unpad(self, a: mx.array) -> mx.array:
        """[B, T, ...] -> [N, W]."""
        a = a.reshape(self.B * self.T, -1)
        return a if self.uniform else mx.take(a, self.unpad_idx, axis=0)


def attend(
    at: Any,
    xn: mx.array,
    slots: Slots,
    i: int,
    plan: KVPlan,
    pack: Pack | None = None,
    verifier: Any = None,
) -> mx.array:
    """One full-attention layer over the rows' windows: keys are written to
    the row's slot at ``n0 .. n0 + T - 1`` and the ragged kernel reads
    ``0 .. n0 + t`` for window token ``t``. ``xn``: [N, D] packed tokens with
    ``pack``, else [B, T, D]."""
    if verifier is not None:
        q, k, v = (
            t[0] for t in verifier._linears((at.q_proj, at.k_proj, at.v_proj), xn[None])
        )
    else:
        q, k, v = at.q_proj(xn), at.k_proj(xn), at.v_proj(xn)
    if pack is not None:
        q, k, v = pack.pad(q), pack.pad(k), pack.pad(v)
    queries, keys, values, gate, _ = attn_chain.prepare_qkv(
        at, q, k, v, None, plan.positions
    )
    B, H, T, D = (int(s) for s in queries.shape)
    HKV = int(keys.shape[1])
    slots._buf(i, keys)
    idx = plan.scatter_index(HKV, slots.cap)
    # _buf allocated this layer's buffers (codes + scales when int8)
    k_buf, v_buf = slots.k[i], slots.v[i]
    assert k_buf is not None and v_buf is not None
    if slots.int8:
        # new rows are quantized on write; the kernel reads codes + scales
        write_int8_rows(slots, i, idx, keys, values)
    else:
        slots.k[i] = _scatter_rows(k_buf, idx, keys)
        slots.v[i] = _scatter_rows(v_buf, idx, values)
    if not slots.int8 and (queries.dtype != mx.bfloat16 or keys.dtype != mx.bfloat16):
        # The ragged Metal kernels accept bf16 only. MTP heads may retain
        # fp16/fp32 weights; keep their arithmetic instead of rounding to bf16.
        stored_k, stored_v = slots.k[i], slots.v[i]
        assert stored_k is not None and stored_v is not None
        fallbacks.record(
            "ragged_attention_dtype",
            lambda: (
                f"ragged Metal kernels take bf16; q {queries.dtype} / k {keys.dtype} ran masked SDPA (MTP head kept in fp16 / fp32)"
            ),
        )
        # slice before the gather: take on the whole CAP row copied the unused keys too
        ks = mx.take(stored_k[..., : plan.max_length, :], plan.slot_ids, axis=0)
        vs = mx.take(stored_v[..., : plan.max_length, :], plan.slot_ids, axis=0)
        positions = mx.array(plan.n0, dtype=mx.int32)[:, None] + mx.arange(T)[None, :]
        mask = mx.arange(plan.max_length)[None, None, :] <= positions[:, :, None]
        out = mx.fast.scaled_dot_product_attention(
            queries, ks, vs, scale=at.scale, mask=mask[:, None, :, :]
        )
    else:
        # int8 rows run the same token-tile family as bf16 (the int8 tile kernel dequantizes in-kernel), so
        # plain decode, MTP verify and tree verify share one arithmetic
        # tile attention kernel takes at most 8 query heads per KV head (TREE_VERIFY_SHAPE.max_gqa)
        # one token a row: the tile kernel serves 8 tokens a launch, so it padded the row's one to 8 and computed all of them
        tile = ra.tile_for(D, H // HKV) and (T > 1 or slots.int8)
        k_now, v_now = slots.k[i], slots.v[i]
        assert k_now is not None and v_now is not None
        out = ra.ragged_decode_attention(
            queries,
            k_now,
            v_now,
            plan.lengths,
            at.scale,
            max_length=plan.max_length,
            k_scales=slots.ks[i] if slots.int8 else None,
            v_scales=slots.vs[i] if slots.int8 else None,
            row_lengths=plan.length_list,
            slots=plan.slot_ids,
            impl="tile" if tile else "auto",
        )
    out = attn_chain.gated_output(out, gate)
    out = out if pack is None else pack.unpad(out)
    if verifier is not None:
        return cast(mx.array, verifier._linear(at.o_proj, out[None])[0])
    return cast(mx.array, at.o_proj(out))
