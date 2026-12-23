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
key tile is read from DRAM once per 64 rows instead of once per row. SPEC-20 removed the fp32 score workspace
entirely: the score kernel writes only each block's 12-bit bin (u16, ``score >> 19``); the select's 12-bit (4096-bin)
Pass 1 histogram and Pass 2 word scan read the bins, emitting the provisional strictly-above bitmap plus the cut
bin's candidate block ids; a refine kernel recomputes the candidates' fp32 values through the same MPP
``matmul2d`` path (bitwise-equal to what the score kernel computed -- measured), runs the zero-loop 8-bit sub-passes
and the descending tie walk, and writes the final bitmap. The workspace is the bins plus small per-row lists -- no
944 MB fp32 buffer at 450K -- and its allocation cost with it.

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

from yunshu_engine import engagement, settings

_C_QSA_ZEN_CALLS = engagement.cheap("qsa.zen.calls")
_C_QSA_ZEN_ROWS = engagement.cheap("qsa.zen.rows")

logger = logging.getLogger(__name__)


PREFILL_ROWS = 64  # query rows one score threadgroup owns (ZenQSA's QSA_PREFILL_ROWS)
# The score-workspace budget per indexer call (MiB), from YUNSHU_QSA_SCORE_BUDGET_MB. SPEC-20: the workspace
# is now the u16 bins + candidate lists + bitmaps (2 B/block + ~7.7 KB/row + the bitmaps), not the fp32 scores.
# ZenQSA's own bound is 32 MiB (its SLC residency); on this machine that bound forces 64-row
# batches at 115200 blocks -- 320 per-chunk evals (host syncs draining the lazy graph) per
# 2048-row span and 64-threadgroup select launches (rsi/READY-S13 step 1, job 1212-040023).
# A bigger budget is not monotonically better in the engine: the score buffer's allocation
# costs time proportional to its size under the engine's allocator state (diag2, job
# 1212-080825: a 944 MB buffer call costs 32.2 ms in-engine vs 15.0 ms bare; a 267 MB buffer
# call 23.1 vs 15.7), so 256 MiB is the measured sweet spot -- the sync/occupancy win with a
# buffer the engine handles (the 128K served arm: 268 MB buffers, indexer_kernel 43.32 ->
# 34.24 us/token). The workspace stays bounded by one batch's bins + candidate lists + bitmaps
# (cache_rows x (2*blocks + ZEN_MAX_CAND*4 + 16 + 2*mask_words*4) bytes <= budget); the picks do not
# depend on the batch split (a row's scores are the same either way).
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
# The per-row candidate list length (MSL ZEN_MAX_CAND): a cut bin larger than this takes the refine
# kernel's dense path (SPEC-20). The host sizes the candidate-list workspace from it.
ZEN_MAX_CAND = 1920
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
// SPEC-20: the fp32 score workspace is gone. This writes each block's 12-bit bin (u16, `score >> 19` -- the key
// the select's histogram used to derive from the fp32) and nothing else. The acc arithmetic below is unchanged
// (head-order relu-sum, divide, -0.0 normalization), and the refine kernel reproduces the same fp32 value
// bitwise through the same MPP matmul2d path (measured: 0 mismatches of 524288, job 1212-141906), so the bin
// written here is the number main's select derived from the fp32.
inline void zen_store_bins(threadgroup const float* products, device ushort* BINS, uint row0, uint nrows,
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
  device ushort* db = BINS + uint(row) * stride + b;
  db[0] = ushort(as_type<uint>(acc.x) >> 19u);
  if (b + 1u < lim) db[1] = ushort(as_type<uint>(acc.y) >> 19u);
  if (b + 2u < lim) db[2] = ushort(as_type<uint>(acc.z) >> 19u);
  if (b + 3u < lim) db[3] = ushort(as_type<uint>(acc.w) >> 19u);
}

// SPEC-20: the refine kernel's tile -- 32 gathered-or-dense keys plus one row's worth of matmul products
// (M=16: this row's 4 head columns + 12 dummy columns reading the host's zero padding; columns are
// independent in matmul2d and the real columns are bitwise the score kernel's -- measured 0 mismatches of
// 524288, job 1212-141906). 10 KiB of threadgroup.
struct ZenRefineTile {
  alignas(16) bfloat k[32u * ZEN_DIM];
  alignas(16) float products[16u * 32u];
};

// The score kernel's matmul + zen_store_bins arithmetic, on a threadgroup tile that is already staged:
// MPP matmul2d (M=16, N=32, D=128, the score kernel's descriptor flags), then the head-order relu-sum as a
// float4 view, the divide and the -0.0 normalization. Writes 32 fp32 values; barriers leave the tile ready
// for the next staging. `vals` may point past a 32-slot region (the fast path's last tile writes unused
// slots inside its region).
inline void zen_refine_values(device bfloat* Qm, threadgroup ZenRefineTile* tile, threadgroup float* vals,
                              float inv, uint tid) {
  using namespace mpp::tensor_ops;
  constexpr ushort M = 16u, N = 32u, D = ZEN_DIM;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  auto kt = tensor(tile->k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
  auto pt = tensor(tile->products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
  auto qt = tensor(Qm, dextents<int, 2>{D, M}, array<int, 2>{1, D});
  auto q0 = qt.template slice<D, M>(0, 0);
  auto k0 = kt.template slice<D, N>(0, 0);
  constexpr auto desc =
      matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
  matmul2d<desc, execution_simdgroups<ZEN_SELECT_THREADS / 32u>> matmul;
  auto dots = matmul.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
  matmul.run(q0, k0, dots);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  dots.store(pt.template slice<N, M>(0, 0));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup const float4* p4 = reinterpret_cast<threadgroup const float4*>(tile->products);
  for (uint idx = tid; idx < 8u; idx += ZEN_SELECT_THREADS) {
    float4 acc = max(p4[(0u * ZEN_HEADS + 0u) * 8u + idx], 0.0f) +
                 max(p4[(0u * ZEN_HEADS + 1u) * 8u + idx], 0.0f) +
                 max(p4[(0u * ZEN_HEADS + 2u) * 8u + idx], 0.0f) +
                 max(p4[(0u * ZEN_HEADS + 3u) * 8u + idx], 0.0f);
    acc /= inv;
    if (acc.x == 0.0f) acc.x = 0.0f;
    if (acc.y == 0.0f) acc.y = 0.0f;
    if (acc.z == 0.0f) acc.z = 0.0f;
    if (acc.w == 0.0f) acc.w = 0.0f;
    vals[idx * 4u + 0u] = acc.x;
    vals[idx * 4u + 1u] = acc.y;
    vals[idx * 4u + 2u] = acc.z;
    vals[idx * 4u + 3u] = acc.w;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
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
    zen_store_bins(tile.products, BINS, row0, uint(nrows), uint(BLOCKS), block0, uint(BLOCKS), comp, inv, tid);
    zen_score_half(q + ZEN_HALF_ROWS * (ZEN_HEADS * ZEN_DIM), tile.k, tile.products);
    zen_store_bins(
        tile.products, BINS, row0 + ZEN_HALF_ROWS, uint(nrows), uint(BLOCKS), block0, uint(BLOCKS), comp, inv, tid);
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
  const int ROWS = int(BINS_shape[0]);
  if (int(row) >= ROWS) return;
  const int BLOCKS = int(BINS_shape[1]);
  const int roff = int(OFF[0]);  // this chunk's first row in the flattened complete array
  const int comp = min(int(COMP[roff + row]), BLOCKS);
  const int words = (comp + 31) / 32;
  const device const ushort* bn = BINS + long(row) * long(BLOCKS);
  device uint* bits = BITS + long(row) * long((BLOCKS + 31) / 32);

  threadgroup atomic_uint hist[4096];
  threadgroup uint simd_counts[ZEN_SIMDGROUPS];
  threadgroup uint threshold[4];
  threadgroup atomic_uint cand_count;

  if (comp <= TOPK) {
    // every complete block is a pick: the row's whole causal range, no cut to find
    for (int w = int(tid); w < words; w += ZEN_SELECT_THREADS) {
      const int n = comp - w * 32;
      bits[w] = (n >= 32) ? 0xFFFFFFFFu : ((1u << n) - 1u);
    }
    if (tid == 0u) COUNT[row] = 0;  // nothing to refine: the refine kernel copies the provisional words
    return;
  }

  // Pass 1: a 12-bit histogram of the bin sidecar -- the same key (score >> 19) the histogram used to
  // derive from the fp32, at half the bytes. Scores are >= 0 after the ReLU sum, so the highest bin holds
  // the largest scores.
  for (uint i = tid; i < 4096u; i += ZEN_SELECT_THREADS)
    atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int b = int(tid); b < comp; b += ZEN_SELECT_THREADS)
    atomic_fetch_add_explicit(&hist[bn[b]], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  zen_threshold(hist, simd_counts, threshold, 4096u, uint(TOPK), tid, lane, sg);
  const uint bin0 = threshold[0];
  const bool all = threshold[2] != 0u;

  // The cut state the refine kernel continues from: {bin0, wanted, all}. SPEC-20 moved the sub-passes, the
  // overflow radix and the tie walk into the refine kernel -- the fp32 score buffer they refined on is gone,
  // and the candidate blocks are recomputed through the same MPP path (bitwise, measured).
  if (tid == 0u) {
    TSTATE[row * 3u + 0u] = int(bin0);
    TSTATE[row * 3u + 1u] = int(threshold[1]);
    TSTATE[row * 3u + 2u] = all ? 1 : 0;
    atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  // Pass 2: the word scan from the sidecar. Strictly-above blocks land in the provisional bitmap; the cut
  // bin's blocks land in this row's candidate list as block ids. A count above the list length is kept
  // true -- the refine kernel's dense path re-derives those rows from the keys.
  const uint per = (uint(words) + ZEN_SIMDGROUPS - 1u) / ZEN_SIMDGROUPS;
  const uint w0 = min(sg * per, uint(words));
  const uint w1 = min(w0 + per, uint(words));
  for (uint w = w0; w < w1; ++w) {
    const uint b = w * 32u + lane;
    const uint top = (b < uint(comp)) ? uint(bn[b]) : 0u;
    const bool take = (b < uint(comp)) && (all ? (top >= bin0) : (top > bin0));
    // the ballot must run in EVERY lane of the simdgroup (inside `if (lane == 0)` it would
    // return only lane 0's bit); only the store is lane-0's.
    const uint takes = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));
    if (lane == 0u) bits[w] = takes;
    if (!all && b < uint(comp) && top == bin0) {
      const uint idx = atomic_fetch_add_explicit(&cand_count, 1u, memory_order_relaxed);
      if (idx < ZEN_MAX_CAND) CAND[row * ZEN_MAX_CAND + idx] = int(b);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0u)
    COUNT[row] = all ? -1 : int(atomic_load_explicit(&cand_count, memory_order_relaxed));
"""

# The refine kernel (SPEC-20): the cut-bin resolution main's select did inline over the fp32 score buffer,
# now fed by values recomputed through the same MPP matmul2d path -- bitwise (measured: 0 mismatches of
# 524288, job 1212-141906). One 256-thread threadgroup per row; three cases:
#   count <= 0            the row has no cut to resolve (comp <= TOPK, or the whole cut bin was taken):
#                         copy the provisional bitmap.
#   count <= ZEN_MAX_CAND the fast path: load the row's candidate ids, bitonic-sort them by block (the
#                         collection order is racy, the tie walk is not), recompute their values in 32-slot
#                         gathered tiles, run the 8-bit sub-passes over the values, then one descending walk
#                         applies the tie budget -- equal keys from the highest index down, the rule
#                         zen_emit_picks implemented.
#   count > ZEN_MAX_CAND  the dense path (adversarial: a cut bin larger than the list): main's overflow
#                         structure over recomputed values -- 12-bit radix rounds sweeping every block tile,
#                         then the per-simdgroup eq counts and descending word walk. Nothing is stored
#                         between sweeps; every sweep recomputes the same bits.
_REFINE_SOURCE = r"""
  const uint tid = thread_position_in_threadgroup.x;
  const uint lane = tid % 32u, sg = tid / 32u;
  const uint row = threadgroup_position_in_grid.x;
  const int ROWS = int(CAND_shape[0]);
  if (int(row) >= ROWS) return;
  const int BLOCKS = int(K_shape[1]);
  const int roff = int(OFF[0]);
  const int comp = min(int(COMP[roff + row]), BLOCKS);
  const int words = (comp + 31) / 32;
  const int count = COUNT[row];
  device const uint* prov = BITS + long(row) * long((BLOCKS + 31) / 32);
  device uint* out = OUT + long(row) * long((BLOCKS + 31) / 32);

  // scratch[4096] is two exclusive views: the fast path splits it into ids (int x 1920), vals (float x
  // 1920) and a 256-bin sub-pass histogram; the dense path uses it whole as a 4096-bin radix histogram.
  threadgroup uint scratch[4096];
  threadgroup ZenRefineTile tile;
  threadgroup float tile_vals[32];
  threadgroup uint simd_counts[ZEN_SIMDGROUPS];
  threadgroup uint threshold[4];

  if (count <= 0) {
    for (int w = int(tid); w < words; w += ZEN_SELECT_THREADS) out[w] = prov[w];
    return;
  }

  device bfloat* Qm = const_cast<device bfloat*>(Q) + long(roff + int(row)) * (ZEN_HEADS * ZEN_DIM);
  device const bfloat* keys = K + long(int(OFF[2])) * long(BLOCKS) * ZEN_DIM;
  uint prefix = uint(TSTATE[row * 3u]) << 19u;
  uint prefix_mask = 4095u << 19u;
  uint wanted = uint(TSTATE[row * 3u + 1u]);
  bool all = TSTATE[row * 3u + 2u] != 0u;

  if (count <= int(ZEN_MAX_CAND)) {
    threadgroup int* ids = reinterpret_cast<threadgroup int*>(scratch);
    threadgroup float* vals =
        reinterpret_cast<threadgroup float*>(scratch + ZEN_MAX_CAND);
    threadgroup atomic_uint* hist = reinterpret_cast<threadgroup atomic_uint*>(scratch + 2 * ZEN_MAX_CAND);

    for (uint i = tid; i < uint(count); i += ZEN_SELECT_THREADS) ids[i] = CAND[row * ZEN_MAX_CAND + i];
    // The network size follows the row's candidate count: the smallest power of two >= count, floored at
    // 32 so the 32-slot recompute tiles always read sorted slots (slots past count hold sentinels). A
    // uniform 2048-slot sort was a fixed ~2.3 ms/call at every depth while the cut bin holds ~8 blocks
    // at 128K and ~28 at 450K -- 66 rounds for 8 keys.
    uint sort_n = 32u;
    while (sort_n < uint(count)) sort_n <<= 1u;
    for (uint i = uint(count) + tid; i < sort_n; i += ZEN_SELECT_THREADS) ids[i] = int(0x7FFFFFFF);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Bitonic sort of the sort_n padded slots ascending by block id (sentinels last). Read phase, barrier,
    // write phase: each pair is owned by its lower-index thread, so the writes are disjoint.
    for (uint k = 2u; k <= sort_n; k <<= 1u) {
      for (uint j = k >> 1u; j > 0u; j >>= 1u) {
        int myA[8], myB[8];
        uint myI[8];
        bool mySwap[8];
        uint cnt = 0u;
        for (uint i = tid; i < sort_n; i += ZEN_SELECT_THREADS) {
          const uint partner = i ^ j;
          if (partner > i) {
            myA[cnt] = int(ids[i]);
            myB[cnt] = int(ids[partner]);
            myI[cnt] = i;
            mySwap[cnt] = ((i & k) == 0u) ? (myA[cnt] > myB[cnt]) : (myA[cnt] < myB[cnt]);
            cnt++;
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint c = 0u; c < cnt; ++c) {
          if (mySwap[c]) {
            ids[myI[c]] = myB[c];
            ids[myI[c] ^ j] = myA[c];
          }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
      }
    }

    // Recompute the sorted candidates' values: 32-slot tiles, keys gathered by block id, the same MPP
    // matmul2d and relu-sum as the score kernel. Slots past count hold sentinels (zero keys); their values
    // land in unused room inside the vals region and are never read.
    for (uint t0 = 0u; t0 < uint(count); t0 += 32u) {
      for (uint c = tid; c < 32u * (ZEN_DIM / 8u); c += ZEN_SELECT_THREADS) {
        const uint slot = t0 + c / (ZEN_DIM / 8u);
        const int blk = ids[slot];
        uint4 data = uint4(0);
        if (blk >= 0 && uint(blk) < uint(BLOCKS)) {
          data = reinterpret_cast<device const uint4*>(keys + long(blk) * ZEN_DIM)[c % (ZEN_DIM / 8u)];
        }
        reinterpret_cast<threadgroup uint4*>(tile.k)[c] = data;
      }
      zen_refine_values(Qm, &tile, vals + t0, DIV[0], tid);
    }

    // The 8-bit sub-passes over the recomputed values -- the same rounds, thresholds and budget updates
    // main's select ran over the gathered fp32 candidates.
    for (int high = 18; high >= 0 && !all; high -= 8) {
      const uint width = min(8u, uint(high) + 1u);
      const uint shift = uint(high) + 1u - width;
      const uint bins = 1u << width;
      if (tid < bins)
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
      threadgroup_barrier(mem_flags::mem_threadgroup);
      for (uint i = tid; i < uint(count); i += ZEN_SELECT_THREADS) {
        const uint v = as_type<uint>(vals[i]);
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

    // The tie walk: the provisional words first, then one descending pass over the sorted candidates with
    // the same rule zen_emit_picks applied -- strictly above the cut key takes unconditionally, equal keys
    // take from the highest index down while the budget lasts.
    for (int w = int(tid); w < words; w += ZEN_SELECT_THREADS) out[w] = prov[w];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
      uint eq_seen = 0u;
      for (int i = int(count) - 1; i >= 0; --i) {
        const uint v = as_type<uint>(vals[i]);
        bool take = false;
        if (v > prefix) {
          take = true;
        } else if ((v & prefix_mask) == prefix) {
          if (all || eq_seen < wanted) take = true;
          eq_seen++;
        }
        if (take) {
          const uint b = uint(ids[i]);
          out[b / 32u] |= 1u << (b % 32u);
        }
      }
    }
    return;
  }

  // ---- the dense path ----
  threadgroup atomic_uint* hist = reinterpret_cast<threadgroup atomic_uint*>(scratch);
  for (int high = 18; high >= 0 && !all; high -= 12) {
    const uint width = min(12u, uint(high) + 1u);
    const uint shift = uint(high) + 1u - width;
    const uint bins = 1u << width;
    for (uint i = tid; i < bins; i += ZEN_SELECT_THREADS)
      atomic_store_explicit(&hist[i], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t0 = 0; t0 < comp; t0 += 32) {
      for (uint c = tid; c < 32u * (ZEN_DIM / 8u); c += ZEN_SELECT_THREADS) {
        const uint b = uint(t0) + c / (ZEN_DIM / 8u);
        uint4 data = uint4(0);
        if (b < uint(comp)) {
          data = reinterpret_cast<device const uint4*>(keys + long(b) * ZEN_DIM)[c % (ZEN_DIM / 8u)];
        }
        reinterpret_cast<threadgroup uint4*>(tile.k)[c] = data;
      }
      zen_refine_values(Qm, &tile, tile_vals, DIV[0], tid);
      for (uint i = tid; i < 32u; i += ZEN_SELECT_THREADS) {
        const int b = t0 + int(i);
        if (b < comp) {
          const uint v = as_type<uint>(tile_vals[i]);
          if ((v & prefix_mask) == prefix)
            atomic_fetch_add_explicit(&hist[(v >> shift) & (bins - 1u)], 1u, memory_order_relaxed);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    zen_threshold(hist, simd_counts, threshold, bins, wanted, tid, lane, sg);
    prefix |= threshold[0] << shift;
    prefix_mask |= (bins - 1u) << shift;
    wanted = threshold[1];
    all = threshold[2] != 0u;
  }

  // The emit (zen_emit_picks' structure over recomputed values). The value sweeps are COLLECTIVE --
  // every word is staged and computed by all 256 threads in lockstep -- because the tile and the value
  // array are threadgroup-wide; only the cheap budget logic runs in the owning simdgroup (the word's
  // sg), between the sweeps' collective barriers. An earlier version partitioned the words across
  // simdgroups and let each recompute its own: eight simdgroups staged different words into the same
  // tile at the same time and the values came out scrambled (the all-equal structure hid it -- every
  // key equal makes every scrambled value equal too). Every word under [0, words) is rewritten by its
  // owner, so the provisional bitmap does not need to merge in.
  const uint per = (uint(words) + ZEN_SIMDGROUPS - 1u) / ZEN_SIMDGROUPS;
  uint equal = 0u;
  for (uint w = 0; w < uint(words); ++w) {
    for (uint c = tid; c < 32u * (ZEN_DIM / 8u); c += ZEN_SELECT_THREADS) {
      const uint b = w * 32u + c / (ZEN_DIM / 8u);
      uint4 data = uint4(0);
      if (b < uint(comp)) {
        data = reinterpret_cast<device const uint4*>(keys + long(b) * ZEN_DIM)[c % (ZEN_DIM / 8u)];
      }
      reinterpret_cast<threadgroup uint4*>(tile.k)[c] = data;
    }
    zen_refine_values(Qm, &tile, tile_vals, DIV[0], tid);
    // the owner simdgroup of this word counts its eq keys (collective values, local tally)
    if (sg == w / per) {
      const int b = int(w * 32u) + int(lane);
      if (b < comp && ((as_type<uint>(tile_vals[lane]) & prefix_mask) == prefix)) equal++;
    }
  }
  equal = simd_sum(equal);
  if (lane == 0u) simd_counts[sg] = equal;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint above = 0u;
  for (uint g = sg + 1u; g < ZEN_SIMDGROUPS; ++g) above += simd_counts[g];
  uint run = 0u;  // equal keys at higher indices, in the words this simdgroup has already passed
  for (int w = int(words) - 1; w >= 0; --w) {
    for (uint c = tid; c < 32u * (ZEN_DIM / 8u); c += ZEN_SELECT_THREADS) {
      const uint b = w * 32u + c / (ZEN_DIM / 8u);
      uint4 data = uint4(0);
      if (b < uint(comp)) {
        data = reinterpret_cast<device const uint4*>(keys + long(b) * ZEN_DIM)[c % (ZEN_DIM / 8u)];
      }
      reinterpret_cast<threadgroup uint4*>(tile.k)[c] = data;
    }
    zen_refine_values(Qm, &tile, tile_vals, DIV[0], tid);
    // the owner simdgroup applies the walk to this word; the descending global order visits every
    // owner's words in its own descending order, so `run` stays the eq count at higher indices
    if (sg == uint(w) / per) {
      const uint b = w * 32u + lane;
      const uint v = (b < uint(comp)) ? as_type<uint>(tile_vals[lane]) : 0u;
      const bool eq = (b < uint(comp)) && ((v & prefix_mask) == prefix);
      const uint equals = uint(static_cast<simd_vote::vote_t>(simd_ballot(eq)));
      const uint at_or_below = (lane >= 31u) ? 0xFFFFFFFFu : ((1u << (lane + 1u)) - 1u);
      const uint hi = popcount(equals) - popcount(equals & at_or_below);  // equal lanes above this one
      const bool take = (b < uint(comp) && v > prefix) || (eq && (all || above + run + hi < wanted));
      const uint takes = uint(static_cast<simd_vote::vote_t>(simd_ballot(take)));  // every lane votes
      if (lane == 0u) out[w] = takes;
      run += popcount(equals);
    }
  }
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
            "score": (_SCORE_SOURCE, ["Q", "K", "COMP", "DIV", "OFF"], ["BINS"]),
            "select": (
                _SELECT_SOURCE.replace("TOPK", str(int(top_k))),
                ["BINS", "COMP", "OFF"],
                ["BITS", "CAND", "COUNT", "TSTATE"],
            ),
            "refine": (
                _REFINE_SOURCE,
                ["CAND", "COUNT", "TSTATE", "BITS", "Q", "K", "DIV", "COMP", "OFF"],
                ["OUT"],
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
    batch row), ``complete`` the per-row complete-block count ``[B, T]``. Rows are processed in batches whose
    score workspace (u16 bins + candidate lists + bitmaps) stays inside the budget
    (``YUNSHU_QSA_SCORE_BUDGET_MB``), each evaluated before the next is built, so the workspace does not grow
    with the context.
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
    if not _C_QSA_ZEN_CALLS[0]:
        logger.info(
            "QSA indexer prefill selection runs as the ZenQSA block indexer (%d rows, %d blocks)",
            batch * rows,
            blocks,
        )
    _C_QSA_ZEN_CALLS[0] += 1
    _C_QSA_ZEN_ROWS[0] += batch * rows

    # [B, T, heads, D] contiguous: a row's 4 heads are then one 512-element run the matmul2d reads directly
    # (ours is [B, heads, T, D], where the heads of a row are T * 128 elements apart).
    q = mx.contiguous(query.transpose(0, 2, 1, 3)).reshape(batch * rows, heads, dim)
    # The refine kernel's matmul reads M=16 columns per row (its 4 head columns + 12 dummy columns), so the
    # last rows would read past the array: four zero rows of padding make every row's read in bounds. The
    # dummy columns are independent of the real ones (measured bitwise, job 1212-141906).
    q_pad = mx.concatenate([q, mx.zeros((4, heads, dim), dtype=q.dtype)])
    keys = mx.contiguous(pooled_keys.reshape(batch, blocks, dim))
    comp = mx.contiguous(complete.astype(mx.int32).reshape(-1))
    div = _divisor(divisor)
    mask_words = (blocks + 31) // 32
    block_tiles = (blocks + SCORE_BLOCKS - 1) // SCORE_BLOCKS
    # The workspace per row (SPEC-20): u16 bins (2 B/block) + the candidate list (ZEN_MAX_CAND ids) +
    # count + cut state + the provisional and final bitmaps. The budget bounds their sum.
    per_row = 2 * blocks + ZEN_MAX_CAND * 4 + 4 + 12 + 2 * mask_words * 4
    cache_rows = max(
        PREFILL_ROWS,
        (_cache_bytes() // per_row // PREFILL_ROWS) * PREFILL_ROWS,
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
            bins = _kernel("score", top_k)(
                inputs=[q, keys, comp, div, off],
                grid=(
                    -(-block_tiles // steps) * SCORE_THREADS,
                    row_tiles * SCORE_THREADS,
                    1,
                ),
                threadgroup=(SCORE_THREADS, 1, 1),
                output_shapes=[(n, blocks)],
                output_dtypes=[mx.uint16],
            )[0]
            prov, cand, count, tstate = _kernel("select", top_k)(
                inputs=[bins, comp, off],
                grid=(n * SELECT_THREADS, 1, 1),
                threadgroup=(SELECT_THREADS, 1, 1),
                # 2-D so the refine/expand kernels' shape builtins read the words-per-row count (the layout
                # is unchanged: row-major, row stride (blocks+31)//32 as the select kernel writes it)
                output_shapes=[(n, mask_words), (n, ZEN_MAX_CAND), (n,), (n * 3,)],
                output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.int32],
            )
            final_bits = _kernel("refine", top_k)(
                inputs=[cand, count, tstate, prov, q_pad, keys, div, comp, off],
                grid=(n * SELECT_THREADS, 1, 1),
                threadgroup=(SELECT_THREADS, 1, 1),
                output_shapes=[(n, mask_words)],
                output_dtypes=[mx.uint32],
            )[0]
            # evaluate the chunk before the next one is built: a lazy graph keeps every chunk's bins,
            # candidate lists and bitmaps allocated until its command buffer completes, which is the
            # workspace growth the batching exists to bound
            picked = _kernel("expand", top_k)(
                inputs=[final_bits, comp, off],
                grid=(n * SELECT_THREADS, 1, 1),
                threadgroup=(SELECT_THREADS, 1, 1),
                output_shapes=[(n * top_k,)],
                output_dtypes=[mx.int32],
            )[0].reshape(n, top_k)
            mx.eval(picked)
            chunks.append(picked)
        per_batch.append(mx.concatenate(chunks, axis=0).reshape(1, rows, top_k))
    return cast(mx.array, mx.concatenate(per_batch, axis=0))
