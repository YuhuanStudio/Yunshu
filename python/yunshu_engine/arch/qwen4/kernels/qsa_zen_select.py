# Upstream (derived): ZenCompute/ZenQSA-Metal @ f9e3325 (Apache-2.0), kernels/qsa_block_indexer.metal
#   (qsa_indexer_score_tiled64 and qsa_indexer_select_2pass, with their helpers qsa_load_index_keys,
#   qsa_score_tile_matmul, qsa_store_scores_vec4, qsa_radix_threshold, qsa_fast_threshold and
#   qsa_emit_bitmap_fallback); their paged index storage is dropped (our pooled keys are one contiguous array),
#   the select writes each row's picked block indices instead of a bitmap for a tile-union block list, and exact
#   ties at the cut are taken from the HIGHEST block index down (theirs: lowest up). See THIRD_PARTY_NOTICES.md.
"""The Qwen4 QSA indexer's prefill block selection: a 64-row shared-key score and a 2-pass ballot select.

``qsa_fused_select.select_tiled`` scores a row tile with an fp32 matmul (every pooled key read once per row) and then
runs ``select_blocks``, one 1024-thread threadgroup per row that re-reads the scores four times. Here the score runs on
the M5 tensor units with 64 query rows per threadgroup sharing each staged tile of 32 pooled keys (two 32-row
``matmul2d`` passes, M = 32 rows x 4 indexer heads = 128, N = 32 blocks, D = 128, bf16 in and fp32 accumulate), so a
key tile is read from DRAM once per 64 rows instead of once per row, and the selection is ZenQSA's 12-bit (4096-bin)
Pass 1 histogram plus a fused Pass 2 that emits the strictly-above blocks and gathers the cut bin's candidates into
threadgroup memory, refined by zero-loop 8-bit sub-passes over those candidates.

Same contract and result as ``qsa_fused_select.select_blocks`` (the score of a block is the sum over the 4 heads of
``max(score, 0)`` in head order divided by ``sqrt(head_dim)``, blocks at or past the row's complete count excluded, the
top ``top_k`` picked, ascending with ``-1`` first, equal scores at the cut taken from the highest index down). The
arithmetic is not bit-identical to ``f32 @ f32``: bf16 operands are exact in fp32 and a bf16 x bf16 product is exact
in fp32, so only the summation order of the dot product changes and a score can differ in its last bits, flipping a
near tie at the cut. That is what ``yunshu-verify quality`` judges.

Rows arrive 64-aligned (``select_tiled`` keeps the 0-63 leftover on the existing path); a row's picks depend on that
row alone, so the result does not depend on how a prompt is split into chunks. Decode and verify windows stay on
``qsa_split_select``.
"""

from __future__ import annotations

import logging
from typing import Any, cast

import mlx.core as mx

from yunshu_engine import settings

logger = logging.getLogger(__name__)

COUNTS: dict = {"calls": 0, "rows": 0}

PREFILL_ROWS = 64  # query rows one score threadgroup owns (ZenQSA's QSA_PREFILL_ROWS)
# The fp32 score workspace budget per indexer call (MiB), from YUNSHU_QSA_SCORE_BUDGET_MB.
# ZenQSA's own bound is 32 MiB (its SLC residency); on this machine that bound forces 64-row
# batches at 115200 blocks -- 320 per-chunk evals (host syncs draining the lazy graph) per
# 2048-row span and 64-threadgroup select launches (rsi/READY-S13 step 1, job 1212-040023).
# A bigger budget is not monotonically better in the engine: the score buffer's allocation
# costs time proportional to its size under the engine's allocator state (diag2, job
# 1212-080825: a 944 MB buffer call costs 32.2 ms in-engine vs 15.0 ms bare; a 267 MB buffer
# call 23.1 vs 15.7), so 256 MiB is the measured sweet spot -- the sync/occupancy win with a
# buffer the engine handles (the 128K served arm: 268 MB buffers, indexer_kernel 43.32 ->
# 34.24 us/token). The workspace stays bounded by one batch's scores (cache_rows x blocks x 4
# bytes <= budget); the picks do not depend on the batch split (a row's scores are the same
# either way).
DEFAULT_SCORE_BUDGET_MB = 256


def _cache_bytes() -> int:
    mb = settings.get_int("YUNSHU_QSA_SCORE_BUDGET_MB")
    if not mb or mb <= 0:
        mb = DEFAULT_SCORE_BUDGET_MB
    return int(mb) << 20


# threadgroups a score dispatch targets, so a large GPU stays saturated at 32K history
MIN_SCORE_GROUPS = 256
MAX_STEPS = 8  # most 32-block tiles one score threadgroup walks

DIM = 128  # QSA_INDEXER_DIM
HEADS = 4  # QSA_INDEXER_HEADS
SCORE_BLOCKS = 32  # QSA_SCORE_BLOCKS: pooled keys staged per matmul pass
SCORE_THREADS = 256  # QSA_SCORE_THREADS
SELECT_THREADS = 256  # QSA_SELECT_THREADS

_HEADER = r"""
#include <metal_atomic>
#include <metal_simdgroup>
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define ZEN_DIM 128u
#define ZEN_HEADS 4u
#define ZEN_BLOCKS_PER_TILE 32u
#define ZEN_HALF_ROWS 32u
#define ZEN_ROWS 64u
#define ZEN_SCORE_THREADS 256u
#define ZEN_SELECT_THREADS 256u
#define ZEN_SIMDGROUPS (ZEN_SELECT_THREADS / 32u)
#define ZEN_KEY_CHUNKS (ZEN_DIM * sizeof(bfloat) / sizeof(uint4))
#define ZEN_GROUPS_PER_ROW (ZEN_BLOCKS_PER_TILE / 4u)
#define ZEN_MAX_CAND 1920u

// ZenQSA's QsaPrefillScoreTile: 24 KiB of threadgroup, both members 16-byte aligned -- the MPP
// tensor ops and the uint4 key loads require it; a bare threadgroup array would be 2/4-byte aligned.
struct ZenScoreTile {
  alignas(16) bfloat k[ZEN_BLOCKS_PER_TILE * ZEN_DIM];
  alignas(16) float products[ZEN_HALF_ROWS * ZEN_HEADS * ZEN_BLOCKS_PER_TILE];
};

// One 32-row half of the 64-row score tile: M = 32 rows x 4 indexer heads, N = 32 pooled blocks, D = 128.
// The query is read straight from device memory (ZenQSA measured that ahead of staging it in threadgroup memory);
// only the 32 staged keys and this half's products share the tile.
inline void zen_score_half(device bfloat* q, threadgroup bfloat* tile_k, threadgroup float* products) {
  using namespace mpp::tensor_ops;
  constexpr ushort M = ZEN_HALF_ROWS * ZEN_HEADS, N = ZEN_BLOCKS_PER_TILE, D = ZEN_DIM;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto kt = tensor(tile_k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto pt = tensor(products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto qt = tensor(q, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = kt.template slice<D, N>(0, 0);
  constexpr auto desc =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<ZEN_SCORE_THREADS / 32u>> matmul;
  auto dots = matmul.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  matmul.run(q0, k0, dots);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  dots.store(pt.template slice<N, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Stage 32 pooled block keys into the tile. No page table: a block is an offset into the contiguous key bank.
inline void zen_load_keys(threadgroup bfloat* tile_k, device const bfloat* keys, uint block0, uint blocks,
                          uint tid) {
  for (uint c = tid; c < ZEN_BLOCKS_PER_TILE * ZEN_KEY_CHUNKS; c += ZEN_SCORE_THREADS) {
    const uint b = block0 + c / ZEN_KEY_CHUNKS;
    uint4 data = uint4(0);
    if (b < blocks) {
      data = reinterpret_cast<device const uint4*>(keys + uint(b) * ZEN_DIM)[c % ZEN_KEY_CHUNKS];
    }
    reinterpret_cast<threadgroup uint4*>(tile_k)[c] = data;
  }
}

// The float4 ReLU-sum over the 4 indexer heads and the divide, for the blocks below this row's complete count.
// products[m * 32 + n] holds row m / 4 head m % 4 against block n, so the four heads of one float4 are 32 apart.
inline void zen_store_scores(threadgroup const float* products, device float* scores, uint row0, uint nrows,
                             uint stride, uint block0, uint blocks, device const int* comp, float inv, uint tid) {
  const uint r = tid / ZEN_GROUPS_PER_ROW, g = tid % ZEN_GROUPS_PER_ROW;
  const uint row = row0 + r;
  if (row >= nrows) return;
  const uint lim = min(uint(comp[row]), blocks);
  const uint b = block0 + g * 4u;
  if (b >= lim) return;
  threadgroup const float4* p4 = reinterpret_cast<threadgroup const float4*>(products);
  float4 acc = max(p4[(r * ZEN_HEADS + 0u) * ZEN_GROUPS_PER_ROW + g], 0.0f) +
               max(p4[(r * ZEN_HEADS + 1u) * ZEN_GROUPS_PER_ROW + g], 0.0f) +
               max(p4[(r * ZEN_HEADS + 2u) * ZEN_GROUPS_PER_ROW + g], 0.0f) +
               max(p4[(r * ZEN_HEADS + 3u) * ZEN_GROUPS_PER_ROW + g], 0.0f);
  acc /= inv;
  // a -0.0 score reads back as the largest uint and would sort above every real one (all four heads of a block
  // can relu to -0.0); the comparison is per component because `if` takes a scalar in MSL
  if (acc.x == 0.0f) acc.x = 0.0f;
  if (acc.y == 0.0f) acc.y = 0.0f;
  if (acc.z == 0.0f) acc.z = 0.0f;
  if (acc.w == 0.0f) acc.w = 0.0f;
  device float* dst = scores + uint(row) * stride + b;
  if ((stride & 3u) == 0u && b + 4u <= lim) {
    *reinterpret_cast<device float4*>(dst) = acc;
  } else {
    dst[0] = acc.x;
    if (b + 1u < lim) dst[1] = acc.y;
    if (b + 2u < lim) dst[2] = acc.z;
    if (b + 3u < lim) dst[3] = acc.w;
  }
}

// The cut bin of a histogram scanned from the top: the bin holding the `wanted`-th largest key.
// threshold = {bin, how many of that bin are still wanted, whether the whole bin is wanted, its count}.
inline void zen_threshold(threadgroup atomic_uint* hist, threadgroup uint* simd_counts,
                          threadgroup uint* threshold, uint bins, uint wanted, uint tid, uint lane, uint sg) {
  constexpr uint kRun = (1u << 12u) / ZEN_SELECT_THREADS;
  uint run[kRun];
  uint local = 0u;
  for (uint j = 0; j < kRun; ++j) {
    const uint below = tid * kRun + j;
    run[j] = (below < bins)
                 ? atomic_load_explicit(&hist[bins - 1u - below], memory_order_relaxed)
                 : 0u;
    local += run[j];
  }
  const uint inclusive = simd_prefix_inclusive_sum(local);
  if (lane == 31u) simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - local;
  for (uint g = 0; g < sg; ++g) above += simd_counts[g];
  if (above < wanted && above + local >= wanted) {
    for (uint j = 0; j < kRun; ++j) {
      if (above + run[j] >= wanted) {
        threshold[0] = bins - 1u - (tid * kRun + j);
        threshold[1] = wanted - above;
        threshold[2] = uint(run[j] == wanted - above);
        threshold[3] = run[j];
        break;
      }
      above += run[j];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The same for at most one bin per thread (the sub-passes over the gathered candidates never exceed 256 bins).
inline void zen_fast_threshold(threadgroup atomic_uint* hist, threadgroup uint* simd_counts,
                               threadgroup uint* threshold, uint bins, uint wanted, uint tid, uint lane,
                               uint sg) {
  const uint cnt = (tid < bins)
                       ? atomic_load_explicit(&hist[bins - 1u - tid], memory_order_relaxed)
                       : 0u;
  const uint inclusive = simd_prefix_inclusive_sum(cnt);
  if (lane == 31u) simd_counts[sg] = inclusive;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = inclusive - cnt;
  for (uint g = 0; g < sg; ++g) above += simd_counts[g];
  if (above < wanted && above + cnt >= wanted) {
    threshold[0] = bins - 1u - tid;
    threshold[1] = wanted - above;
    threshold[2] = uint(cnt == wanted - above);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// The deterministic pass for exact ties at the cut: every block strictly above the cut key, plus enough blocks
// exactly at it that the row reaches `wanted` picks. ZenQSA takes those from the lowest index up; the QSA indexer
// contract takes them from the HIGHEST index down, so the equal-count runs downward here -- the simdgroups above,
// then the words above within a simdgroup, then the lanes above within a word.
inline void zen_emit_picks(device const float* s, uint comp, uint words, device uint* bits, uint prefix,
                           uint prefix_mask, uint wanted, bool all, threadgroup uint* simd_counts, uint lane,
                           uint sg) {
  const uint per = (words + ZEN_SIMDGROUPS - 1u) / ZEN_SIMDGROUPS;
  const uint w0 = min(sg * per, words);
  const uint w1 = min(w0 + per, words);
  uint equal = 0u;
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32u + lane;
    equal += (b < comp && (as_type<uint>(s[b]) & prefix_mask) == prefix) ? 1u : 0u;
  }
  equal = simd_sum(equal);
  if (lane == 0u) simd_counts[sg] = equal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = 0u;
  for (uint g = sg + 1u; g < ZEN_SIMDGROUPS; ++g) above += simd_counts[g];
  uint run = 0u;  // equal keys at higher indices, in the words this simdgroup has already passed
  for (int w = int(w1) - 1; w >= int(w0); --w) {
    const uint b = uint(w) * 32u + lane;
    const uint v = (b < comp) ? as_type<uint>(s[b]) : 0u;
    const bool eq = (b < comp) && ((v & prefix_mask) == prefix);
    const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(eq)));
    const uint at_or_below = (lane >= 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
    const uint hi = popcount(equals) - popcount(equals & at_or_below);  // equal lanes above this one
    const bool take =
        (b < comp && v > prefix) || (eq && (all || above + run + hi < wanted));
    const uint takes = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));  // every lane votes
    if (lane == 0u) bits[w] = takes;
    run += popcount(equals);
  }
}

// Exclusive scan of one count per thread through 8 simdgroups. The collectives run in EVERY lane
// (inside `if (lane == 0)` they would return only lane 0's value -- measured 2026-12-11); only the
// store is lane-0's. Same shape as qsa_fused_select's tg_exclusive_scan.
inline int zen_scan(int x, threadgroup int* sums, uint tid, thread int& total) {
  int local = simd_prefix_exclusive_sum(x);
  uint sg = tid / 32u, lane = tid % 32u;
  int sgtotal = simd_sum(x);
  if (lane == 0u) sums[sg] = sgtotal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int base = 0;
  total = 0;
  for (uint i = 0; i < ZEN_SIMDGROUPS; i++) {
    int s = sums[i];
    if (i < sg) base += s;
    total += s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return base + local;
}
"""

# 64 query rows per threadgroup, two 32-row matmul2d passes over each staged tile of 32 pooled keys.
# OFF = {first row of this batch in the flattened query, rows in this batch, pooled-key bank, 32-block tiles per
# threadgroup, words per bitmap row}; the pooled keys are one contiguous [bank, blocks, 128] array, so a block is an
# offset, not a page. The select and expand kernels take the same OFF: they read OFF[0] because their rows are
# chunk-local while COMP is the whole flattened [batch * rows] array, and expand reads OFF[1]/OFF[4] for its row
# count and bitmap stride (the BITS_shape builtin measured unreliable for the intermediate bitmap).
_SCORE_SOURCE = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const int roff = int(OFF[0]);
  const int nrows = int(OFF[1]);
  const int bank = int(OFF[2]);
  const int steps = int(OFF[3]);
  const int BLOCKS = int(K_shape[1]);
  const int block_tiles = (BLOCKS + 31) / 32;
  const uint row0 = threadgroup_position_in_grid.y * ZEN_ROWS;
  const int step_begin = int(threadgroup_position_in_grid.x) * steps;
  if (row0 + ZEN_ROWS > uint(nrows) || step_begin >= block_tiles) return;
  const int step_end = min(block_tiles, step_begin + steps);

  threadgroup ZenScoreTile tile;

  device bfloat* q = const_cast<device bfloat*>(Q) + long(roff + int(row0)) * (ZEN_HEADS * ZEN_DIM);
  device const bfloat* keys = K + long(bank) * long(BLOCKS) * ZEN_DIM;
  device const int* comp = COMP + roff;
  const float inv = DIV[0];

  for (int s = step_begin; s < step_end; ++s) {
    const uint block0 = uint(s) * ZEN_BLOCKS_PER_TILE;
    zen_load_keys(tile.k, keys, block0, uint(BLOCKS), tid);
    zen_score_half(q, tile.k, tile.products);
    zen_store_scores(tile.products, S, row0, uint(nrows), uint(BLOCKS), block0, uint(BLOCKS), comp, inv, tid);
    zen_score_half(q + ZEN_HALF_ROWS * (ZEN_HEADS * ZEN_DIM), tile.k, tile.products);
    zen_store_scores(
        tile.products, S, row0 + ZEN_HALF_ROWS, uint(nrows), uint(BLOCKS), block0, uint(BLOCKS), comp, inv, tid);
    if (s + 1 < step_end)
      threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""

# ZenQSA's 2-pass select, writing each row's picked blocks instead of a bitmap for a block-list builder.
# Pass 1 histograms the top 12 bits; Pass 2 emits the strictly-above words and gathers the cut bin's candidates
# (<= 1920) into threadgroup memory; the zero-loop 8-bit sub-passes finish the cut key inside those candidates.
_SELECT_SOURCE = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = tid % 32u, sg = tid / 32u;
  const uint row = threadgroup_position_in_grid.x;
  const int ROWS = int(S_shape[0]);
  if (int(row) >= ROWS) return;
  const int BLOCKS = int(S_shape[1]);
  const int roff = int(OFF[0]);  // this chunk's first row in the flattened complete array
  const int comp = min(int(COMP[roff + row]), BLOCKS);
  const int words = (comp + 31) / 32;
  const device const float* s = S + long(row) * long(BLOCKS);
  device uint* bits = BITS + long(row) * long((BLOCKS + 31) / 32);

  threadgroup atomic_uint hist[4096];
  threadgroup uint cand[ZEN_MAX_CAND];
  threadgroup uint cand_blk[ZEN_MAX_CAND];
  threadgroup uint simd_counts[ZEN_SIMDGROUPS];
  threadgroup uint threshold[4];
  threadgroup atomic_uint cand_count;

  if (comp <= TOPK) {
    // every complete block is a pick: the row's whole causal range, no cut to find
    for (int w = int(tid); w < words; w += ZEN_SELECT_THREADS) {
      const int n = comp - w * 32;
      bits[w] = (n >= 32) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    }
    return;
  }

  // Pass 1: a 12-bit histogram of the top of the scores. They are >= 0 after the ReLU sum, so the uint order is
  // the float order and the highest bin holds the largest scores.
  for (uint i = tid; i < 4096u; i += ZEN_SELECT_THREADS)
    atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int b = int(tid); b < comp; b += ZEN_SELECT_THREADS)
    atomic_fetch_add_explicit(&hist[as_type<uint>(s[b]) >> 19u], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  zen_threshold(hist, simd_counts, threshold, 4096u, uint(TOPK), tid, lane, sg);
  const uint bin0 = threshold[0];
  uint prefix = bin0 << 19u;
  uint prefix_mask = 4095u << 19u;
  uint wanted = threshold[1];
  bool all = threshold[2] != 0u;
  const uint bin0_count = threshold[3];

  if (all || bin0_count <= ZEN_MAX_CAND) {
    if (!all && tid == 0u)
      atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint per = (uint(words) + ZEN_SIMDGROUPS - 1u) / ZEN_SIMDGROUPS;
    const uint w0 = min(sg * per, uint(words));
    const uint w1 = min(w0 + per, uint(words));
    for (uint w = w0; w < w1; ++w) {
      const uint b = w * 32u + lane;
      const uint v = (b < uint(comp)) ? as_type<uint>(s[b]) : 0u;
      const uint top = v >> 19u;
      const bool take = (b < uint(comp)) && (all ? (top >= bin0) : (top > bin0));
      // the ballot must run in EVERY lane of the simdgroup (inside `if (lane == 0)` it would
      // return only lane 0's bit); only the store is lane-0's.
      const uint takes = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
      if (lane == 0u) bits[w] = takes;
      if (!all && b < uint(comp) && top == bin0) {
        const uint idx = atomic_fetch_add_explicit(&cand_count, 1u, memory_order_relaxed);
        cand[idx] = v;
        cand_blk[idx] = b;
      }
    }
    if (all) return;

    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint count = atomic_load_explicit(&cand_count, memory_order_relaxed);
    // 19 bits are still open below bin0: zero-loop 1-bin-per-thread 8-bit sub-passes over the candidates only.
    for (int high = 18; high >= 0 && !all; high -= 8) {
      const uint width = min(8u, uint(high) + 1u);
      const uint shift = uint(high) + 1u - width;
      const uint bins = 1u << width;
      if (tid < bins)
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < count; i += ZEN_SELECT_THREADS) {
        const uint v = cand[i];
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&hist[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      zen_fast_threshold(hist, simd_counts, threshold, bins, wanted, tid, lane, sg);
      prefix |= threshold[0] << shift;
      prefix_mask |= (bins - 1u) << shift;
      wanted = threshold[1];
      all = threshold[2] != 0u;
    }
    // A cut bin whose count equals the remaining wanted (all) falls through to zen_emit_picks,
    // which with all=true takes every key >= the final prefix -- exactly the pick set. The
    // upstream-style OR-in fast path (adding only the prefix-matching candidates to Pass 2's
    // strictly-above words) silently dropped the candidates strictly above that bin: measured
    // shortfalls of 1/12/62 picks on random data 2026-12-11 (reproduced in rsi/s1_sim.py).
  } else {
    // more candidates in the cut bin than threadgroup memory holds: finish the radix over device memory
    for (int high = 18; high >= 0 && !all; high -= 12) {
      const uint width = min(12u, uint(high) + 1u);
      const uint shift = uint(high) + 1u - width;
      const uint bins = 1u << width;
      for (uint i = tid; i < bins; i += ZEN_SELECT_THREADS)
        atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (int b = int(tid); b < comp; b += ZEN_SELECT_THREADS) {
        const uint v = as_type<uint>(s[b]);
        if ((v & prefix_mask) == prefix)
          atomic_fetch_add_explicit(&hist[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      zen_threshold(hist, simd_counts, threshold, bins, wanted, tid, lane, sg);
      prefix |= threshold[0] << shift;
      prefix_mask |= (bins - 1u) << shift;
      wanted = threshold[1];
      all = threshold[2] != 0u;
    }
  }

  // exact ties straddle the cut (or the overflow path): one deterministic pass, equal keys from the top down
  zen_emit_picks(s, uint(comp), uint(words), bits, prefix, prefix_mask, wanted, all, simd_counts, lane, sg);
"""

# The row's picks in ascending block order (a word's bit order is its block order), -1 left padding.
_EXPAND_SOURCE = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint row = threadgroup_position_in_grid.x;
  // dimensions come from OFF (roff, nrows, bank, steps, mask_words), not from BITS_shape: the
  // shape builtin read back 1 for this intermediate's second dimension (measured 2026-12-11).
  const int ROWS = int(OFF[1]);
  if (int(row) >= ROWS) return;
  const int MASK_WORDS = int(OFF[4]);
  const int roff = int(OFF[0]);  // this chunk's first row in the flattened complete array
  const int comp = min(int(COMP[roff + row]), MASK_WORDS * 32);
  const int words = min((comp + 31) / 32, MASK_WORDS);  // the select kernel writes at most this many
  const device const uint* bits = BITS + long(row) * long(MASK_WORDS);
  device int* o = OUT + long(row) * TOPK;
  threadgroup int sums[ZEN_SIMDGROUPS];

  const int chunk = (words + ZEN_SELECT_THREADS - 1) / ZEN_SELECT_THREADS;
  const int lo = min(int(tid) * chunk, words);
  const int hi = min(lo + chunk, words);
  int cnt = 0;
  for (int w = lo; w < hi; w++) cnt += popcount(bits[w]);
  int total;
  const int excl = zen_scan(cnt, sums, tid, total);
  const int m = TOPK - total;
  for (int i = int(tid); i < m; i += ZEN_SELECT_THREADS) o[i] = -1;
  int pos = m + excl;
  for (int w = lo; w < hi; w++) {
    const uint word = bits[w];
    for (uint bit = 0; bit < 32u; bit++) {
      if (((word >> bit) & 1u) != 0u && pos < TOPK) o[pos++] = int(w) * 32 + int(bit);
    }
  }
"""

_KERNELS: dict[Any, Any] = {}
_SCALES: dict[float, mx.array] = {}


def _kernel(kind: str, top_k: int) -> Any:
    key = (kind, top_k)
    kernel = _KERNELS.get(key)
    if kernel is None:
        source, inputs, outputs = {
            "score": (_SCORE_SOURCE, ["Q", "K", "COMP", "DIV", "OFF"], ["S"]),
            "select": (
                _SELECT_SOURCE.replace("TOPK", str(int(top_k))),
                ["S", "COMP", "OFF"],
                ["BITS"],
            ),
            "expand": (
                _EXPAND_SOURCE.replace("TOPK", str(int(top_k))),
                ["BITS", "COMP", "OFF"],
                ["OUT"],
            ),
        }[kind]
        kernel = _KERNELS[key] = mx.fast.metal_kernel(
            name=f"yunshu_qsa_zen_{kind}_k{top_k}",
            input_names=inputs,
            output_names=outputs,
            source=source,
            header=_HEADER,
        )
    return kernel


def _divisor(divisor: float) -> mx.array:
    scale = _SCALES.get(divisor)
    if scale is None:
        scale = _SCALES[divisor] = mx.array([divisor], dtype=mx.float32)
    return scale


def eligible(query: mx.array, pooled_keys: mx.array, top_k: int) -> bool:
    """True for a ``select_tiled`` call the ZenQSA indexer takes: the ported geometry (4 indexer heads of 128),
    bf16 operands and more blocks than ``top_k`` (at or below it every complete block is a pick, which the existing
    one-kernel path does without a score buffer)."""
    return bool(
        query.ndim == 4
        and pooled_keys.ndim == 4
        and int(query.shape[1]) == HEADS
        and int(query.shape[3]) == DIM
        and int(pooled_keys.shape[1]) == 1
        and int(pooled_keys.shape[3]) == DIM
        and int(pooled_keys.shape[2]) > top_k
        and query.dtype == mx.bfloat16
        and pooled_keys.dtype == mx.bfloat16
    )


def zen_select(
    query: mx.array,
    pooled_keys: mx.array,
    complete: mx.array,
    top_k: int,
    divisor: float,
) -> mx.array:
    """The picks of ``qsa_fused_select.select_tiled`` for a ``query`` whose row count is a multiple of
    ``PREFILL_ROWS``: ``[B, T, top_k]`` int32, ascending with ``-1`` first.

    ``query`` is ``[B, heads, T, D]`` bf16 and ``pooled_keys`` ``[B, 1, blocks, D]`` bf16 (one contiguous bank per
    batch row), ``complete`` the per-row complete-block count ``[B, T]``. Rows are processed in batches whose fp32
    scores stay inside the score-workspace budget (``YUNSHU_QSA_SCORE_BUDGET_MB``), each evaluated before the next
    is built, so the workspace does not grow with the context.
    """
    batch, heads, rows, dim = (int(n) for n in query.shape)
    blocks = int(pooled_keys.shape[2])
    if heads != HEADS or dim != DIM:
        raise ValueError(
            f"qsa_zen_select takes {HEADS} indexer heads of {DIM}, not {heads} of {dim}"
        )
    if rows % PREFILL_ROWS:
        raise ValueError(
            f"qsa_zen_select takes a multiple of {PREFILL_ROWS} rows, not {rows}"
        )
    if not COUNTS["calls"]:
        logger.info(
            "QSA indexer prefill selection runs as the ZenQSA block indexer (%d rows, %d blocks)",
            batch * rows,
            blocks,
        )
    COUNTS["calls"] += 1
    COUNTS["rows"] += batch * rows

    # [B, T, heads, D] contiguous: a row's 4 heads are then one 512-element run the matmul2d reads directly
    # (ours is [B, heads, T, D], where the heads of a row are T * 128 elements apart).
    q = mx.contiguous(query.transpose(0, 2, 1, 3)).reshape(batch * rows, heads, dim)
    keys = mx.contiguous(pooled_keys.reshape(batch, blocks, dim))
    comp = mx.contiguous(complete.astype(mx.int32).reshape(-1))
    div = _divisor(divisor)
    mask_words = (blocks + 31) // 32
    block_tiles = (blocks + SCORE_BLOCKS - 1) // SCORE_BLOCKS
    cache_rows = max(
        PREFILL_ROWS,
        (_cache_bytes() // 4 // blocks // PREFILL_ROWS) * PREFILL_ROWS,
    )

    per_batch: list[mx.array] = []
    for bank in range(batch):
        chunks: list[mx.array] = []
        for lo in range(0, rows, cache_rows):
            hi = min(lo + cache_rows, rows)
            n = hi - lo
            row_tiles = n // PREFILL_ROWS
            # ZenQSA's saturation rule: enough threadgroups to fill the GPU, each walking at most MAX_STEPS tiles
            steps = min(
                MAX_STEPS, max(1, -(-row_tiles * block_tiles // MIN_SCORE_GROUPS))
            )
            off = mx.array(
                [bank * rows + lo, n, bank, steps, mask_words], dtype=mx.int32
            )
            scores = _kernel("score", top_k)(
                inputs=[q, keys, comp, div, off],
                grid=(
                    -(-block_tiles // steps) * SCORE_THREADS,
                    row_tiles * SCORE_THREADS,
                    1,
                ),
                threadgroup=(SCORE_THREADS, 1, 1),
                output_shapes=[(n, blocks)],
                output_dtypes=[mx.float32],
            )[0]
            bits = _kernel("select", top_k)(
                inputs=[scores, comp, off],
                grid=(n * SELECT_THREADS, 1, 1),
                threadgroup=(SELECT_THREADS, 1, 1),
                # 2-D so the expand kernel's BITS_shape[1] is the words-per-row count (the layout is
                # unchanged: row-major, row stride (blocks+31)//32 as the select kernel writes it)
                output_shapes=[(n, mask_words)],
                output_dtypes=[mx.uint32],
            )[0]
            # evaluate the chunk before the next one is built: a lazy graph keeps every chunk's scores allocated
            # until its command buffer completes, which is the workspace growth the batching exists to bound
            picked = _kernel("expand", top_k)(
                inputs=[bits, comp, off],
                grid=(n * SELECT_THREADS, 1, 1),
                threadgroup=(SELECT_THREADS, 1, 1),
                output_shapes=[(n * top_k,)],
                output_dtypes=[mx.int32],
            )[0].reshape(n, top_k)
            mx.eval(picked)
            chunks.append(picked)
        per_batch.append(mx.concatenate(chunks, axis=0).reshape(1, rows, top_k))
    return cast(mx.array, mx.concatenate(per_batch, axis=0))
