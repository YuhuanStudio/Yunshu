# Derived: mlx-serve reference tree src/plugins/qwen4_exp/
# kernels/qsa_score_slots.metal + qsa/batched_slots.zig qsaScoreSlots (SPEC-27 lever e1, ported
# and adapted: this port writes the RAW per-head fp32 sheet instead of the reference's fused
# relu+head-sum, so yunshu's existing select kernels consume it unchanged; and it templates the
# query window T — the reference's kernel is S=1 only, but the driver's decode steps are
# verify windows of width = picked+1, so T=2 is the dominant shape).
"""Per-slot QSA block scoring for decode rows: one launch scores every row against its own bank.

``select_from_projected`` scores a row's pooled block banks with an fp32 matmul per row — at
long context that matmul reads the whole bank every step (a cached fp32 copy of the bf16 pool:
38.4 MB per QSA layer per 300K row), and with C concurrent rows the C matmuls, C Python
assemblies and C selection launches repeat per step. This module is the batched score side of
SPEC-27 lever (e1): ONE launch scores up to 12 slots (each a row's T-position query window —
T=1 a plain step or a head draft step, T=2 the width-2 MTP verify window, up to MAX_T — with
4 indexer heads and head_dim 128) against their own pooled banks read IN PLACE through named
per-slot pointers: no stacking, no padding, and the banks stay bf16 (the dtype they are
stored in), converted to fp32 in registers. The per-row matmul scores a cached fp32 copy of
the same bank, so the inputs are identical values; the kernel's 4-step butterfly reduction
order differs from the matmul's sum over the 128 dims (the reference's contract bounds that at
2e-4 max diff, and the picked-block set is discrete — the branch's quality gate is the
production-scale check).

The output is the RAW per-head fp32 sheet ``[C, heads, T, nb_max]`` — exactly what
``qsa_fused_select.select_blocks`` consumes for any window width (its relu, head sum, divide
and per-position complete-count mask are the per-row path's own): a slot's columns at or past
its bank length are never written and never read (``select_blocks`` scores ``j < complete``
and ``-inf`` beyond), so rows of different bank lengths share one launch and one sheet.

``score_slots`` declines (returns None) on anything the kernel's contract does not cover —
not bf16, more than 12 slots, a zero-length bank, a query window outside 1..MAX_T — and the
caller keeps the per-row path; it never changes what a row attends to by declining.
"""

from __future__ import annotations

import logging
from functools import partial
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import engagement
from yunshu_engine.kernels import select

_C_QSA_SCORE_SLOTS_CALLS = engagement.cheap("qsa.score_slots.calls")
_CELLS: dict[int, list[int]] = {}  # per-slot-count cells, created on first use

logger = logging.getLogger(__name__)

NSG = 4  # simdgroups per threadgroup (the reference's QSA_SCORE_SLOTS_NSG)
BPS = 8  # block-pairs per simdgroup per pass (the reference's QSA_SCORE_SLOTS_BPS)
MAX_SLOTS = (
    12  # named per-slot bank inputs POOL0..POOL11 (the reference's QSA_SCORE_SLOTS_MAX)
)
MAX_T = (
    4  # query positions per slot: T=1 plain/head steps, T=2 the width-2 verify window;
)
# the register-resident query cost is T*8 float4 per lane, so wider windows decline
HEADS = 4  # indexer heads (config indexer_n_heads)
DIM = 128  # indexer head dim (config indexer_head_dim)

_KERNELS: dict[int, Any] = {}

_HEADER = """
#include <metal_simdgroup>
using namespace metal;
"""

# One threadgroup covers NSG simdgroups x 2 blocks x BPS pairs = 64 blocks; threadgroup.z is the
# slot, threadgroup.x the block chunk. Q is [C, HEADS, T, DIM] bf16 flattened (a slot's T*512
# bf16); meta is int32 [1 + C]: nb_max then each slot's bank length; POOLb is slot b's bank
# [nb, DIM] bf16. @T@ is the query window (a compile-time constant per kernel).
_SOURCE = """
  const uint lane = thread_index_in_simdgroup;
  const uint sub = lane >> 4;
  const uint sl = lane & 15u;
  const uint sg = simdgroup_index_in_threadgroup;
  const int bb = int(threadgroup_position_in_grid.z);
  const int nb_max = meta[0];
  const int nb = meta[1 + bb];
  const int b0 = (int(threadgroup_position_in_grid.x) * NSG + int(sg)) * (2 * BPS) + int(sub);
  if (b0 >= nb) return;

  const device vec<bfloat, 4>* Q4 =
      (const device vec<bfloat, 4>*)Q + (long)bb * @T@ * 128;
  const device vec<bfloat, 4>* P4 = (const device vec<bfloat, 4>*)(
      bb == 1 ? POOL1 : bb == 2 ? POOL2 : bb == 3 ? POOL3 :
      bb == 4 ? POOL4 : bb == 5 ? POOL5 : bb == 6 ? POOL6 : bb == 7 ? POOL7 :
      bb == 8 ? POOL8 : bb == 9 ? POOL9 : bb == 10 ? POOL10 : bb == 11 ? POOL11 : POOL0);

  // The slot's query, register-resident across the block loop: @T@ positions x 4 heads, each
  // lane holding 2 vec4 (8 bf16) per head. Q is flat [C, HEADS, T, DIM] — the query window's
  // natural shape: within slot bb, head h's block is h*@T@*32 vec4 and position t sits at
  // t*32 within it (T=1 folds to the reference's plain per-head stride).
  float4 q[@T@ * 8];
  for (int t = 0; t < @T@; ++t) {
    const int qb = t * 32 + sl * 2;
    q[t * 8 + 0] = float4(Q4[0 * @T@ * 32 + qb]);
    q[t * 8 + 1] = float4(Q4[0 * @T@ * 32 + qb + 1]);
    q[t * 8 + 2] = float4(Q4[1 * @T@ * 32 + qb]);
    q[t * 8 + 3] = float4(Q4[1 * @T@ * 32 + qb + 1]);
    q[t * 8 + 4] = float4(Q4[2 * @T@ * 32 + qb]);
    q[t * 8 + 5] = float4(Q4[2 * @T@ * 32 + qb + 1]);
    q[t * 8 + 6] = float4(Q4[3 * @T@ * 32 + qb]);
    q[t * 8 + 7] = float4(Q4[3 * @T@ * 32 + qb + 1]);
  }

  // RAW per-head fp32 scores, sheet [C, heads, T, nb_max]: slot bb's block starts at
  // bb*4*T*nb_max; position t at +t*nb_max; head h at +h*T*nb_max. (The reference fuses
  // relu + head sum here; this port keeps the sheet raw so select_blocks' own
  // relu/sum/divide/complete-mask consume it unchanged.) The bank loads amortize over the
  // slot's T positions.
  device float* out0 = OUT + (long)bb * 4 * @T@ * nb_max;
  for (int bi = 0; bi < BPS; ++bi) {
    const int blk = b0 + bi * 2;
    if (blk >= nb) break;
    const long poff = (long)blk * 32 + sl * 2;
    const float4 p0 = float4(P4[poff]);
    const float4 p1 = float4(P4[poff + 1]);
    for (int t = 0; t < @T@; ++t) {
      float d0 = dot(q[t * 8 + 0], p0) + dot(q[t * 8 + 1], p1);
      float d1 = dot(q[t * 8 + 2], p0) + dot(q[t * 8 + 3], p1);
      float d2 = dot(q[t * 8 + 4], p0) + dot(q[t * 8 + 5], p1);
      float d3 = dot(q[t * 8 + 6], p0) + dot(q[t * 8 + 7], p1);
      d0 += simd_shuffle_xor(d0, 1); d1 += simd_shuffle_xor(d1, 1);
      d2 += simd_shuffle_xor(d2, 1); d3 += simd_shuffle_xor(d3, 1);
      d0 += simd_shuffle_xor(d0, 2); d1 += simd_shuffle_xor(d1, 2);
      d2 += simd_shuffle_xor(d2, 2); d3 += simd_shuffle_xor(d3, 2);
      d0 += simd_shuffle_xor(d0, 4); d1 += simd_shuffle_xor(d1, 4);
      d2 += simd_shuffle_xor(d2, 4); d3 += simd_shuffle_xor(d3, 4);
      d0 += simd_shuffle_xor(d0, 8); d1 += simd_shuffle_xor(d1, 8);
      d2 += simd_shuffle_xor(d2, 8); d3 += simd_shuffle_xor(d3, 8);
      if (sl == 0u) {
        device float* ot = out0 + (long)t * nb_max;
        ot[blk] = d0;
        ot[@T@ * nb_max + blk] = d1;
        ot[2 * @T@ * nb_max + blk] = d2;
        ot[3 * @T@ * nb_max + blk] = d3;
      }
    }
  }
"""


_decline = partial(select.count_decline, "qsa", "score_slots")


def _kernel(t: int) -> Any:
    kernel = _KERNELS.get(t)
    if kernel is None:
        kernel = _KERNELS[t] = mx.fast.metal_kernel(
            name=f"yunshu_qsa_score_slots_t{t}",
            input_names=[
                "Q",
                "meta",
                "POOL0",
                "POOL1",
                "POOL2",
                "POOL3",
                "POOL4",
                "POOL5",
                "POOL6",
                "POOL7",
                "POOL8",
                "POOL9",
                "POOL10",
                "POOL11",
            ],
            output_names=["OUT"],
            source=_SOURCE.replace("NSG", str(NSG))
            .replace("BPS", str(BPS))
            .replace("@T@", str(int(t))),
            header=_HEADER,
        )
    return kernel


def score_slots(queries: mx.array, banks: list, nbs: list) -> mx.array | None:
    """Raw per-head fp32 score sheet ``[C, HEADS, T, nb_max]`` for C slots, one launch.

    ``queries``: ``[C, HEADS, T, DIM]`` bf16 — each row's indexer query window after its norm
    and rope, read flat in that natural order (element ``(b, h, t, d)`` at flat offset
    ``((b * HEADS + h) * T + t) * DIM + d``; the kernel's per-head stride is ``T * 32`` vec4).
    ``banks``: C arrays, each slot's pooled block bank ``[nb_b, DIM]``
    bf16, contiguous, read in place — the slot's T positions all score against it. ``nbs``:
    each slot's bank length (the sheet's written columns; ``select_blocks``' per-position
    complete counts mask the rest). Returns None — the caller keeps the per-row path — when
    anything is outside the kernel's contract: not bf16, C == 0, C > MAX_SLOTS, a zero-length
    or shape-mismatched bank, a query window outside 1..MAX_T.
    """
    c = len(banks)
    if c == 0:
        _decline("no slots")
        return None
    if c > MAX_SLOTS:
        _decline("too many slots")
        return None
    if queries.dtype != mx.bfloat16 or queries.ndim != 4:
        _decline("queries not bf16 [C, heads, T, dim]")
        return None
    t = int(queries.shape[2])
    if queries.shape[0] != c or queries.shape[1] != HEADS or queries.shape[3] != DIM:
        _decline("queries shape")
        return None
    if t < 1 or t > MAX_T:
        _decline("query window out of range")
        return None
    if len(banks) != len(nbs):
        _decline("banks/nbs length mismatch")
        return None
    nb_max = 0
    for b, nb in zip(banks, nbs, strict=True):  # lengths checked above
        if (
            b.dtype != mx.bfloat16
            or b.ndim != 2
            or b.shape[0] != nb
            or b.shape[1] != DIM
        ):
            _decline("bank not bf16 [nb, dim]")
            return None
        if nb <= 0:
            _decline("empty bank")
            return None
        nb_max = max(
            nb_max, nb
        )  # the sheet is as wide as the largest bank; every bank fits

    _C_QSA_SCORE_SLOTS_CALLS[0] += 1
    slot_cell = _CELLS.get(c)
    if slot_cell is None:
        slot_cell = _CELLS[c] = engagement.cheap(f"qsa.score_slots.slots.{c}")
    slot_cell[0] += 1
    if _C_QSA_SCORE_SLOTS_CALLS[0] == 1:
        logger.info(
            "QSA decode block scoring runs as one per-slot kernel (slots<=%d, bf16 banks in place)",
            MAX_SLOTS,
        )

    meta = mx.array([nb_max, *nbs], dtype=mx.int32)
    q = mx.contiguous(queries.reshape(-1))
    pools = [banks[b] if b < c else banks[0] for b in range(MAX_SLOTS)]
    chunk = NSG * 2 * BPS  # blocks one threadgroup covers
    ntg = (nb_max + chunk - 1) // chunk
    out = _kernel(t)(
        inputs=[q, meta, *pools],
        grid=(ntg * NSG * 32, 1, c),
        threadgroup=(NSG * 32, 1, 1),
        output_shapes=[(c * HEADS * t * nb_max,)],
        output_dtypes=[mx.float32],
    )[0]
    return cast(mx.array, out.reshape(c, HEADS, t, nb_max))
