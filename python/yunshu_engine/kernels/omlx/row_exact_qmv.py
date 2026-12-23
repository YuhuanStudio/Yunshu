# SPDX-License-Identifier: Apache-2.0
"""Multi-row quantized projection with one-row decode arithmetic per row.

Stock ``quantized_matmul`` switches kernels with the row count (``qmv_fast``
or ``qmv`` at one row, ``qmv_wide`` and then tiled qmm for more), so a
speculative verify row and the serial decode step for the same token get
different bits from the same projection. Here every row runs MLX 0.32.2's
one-row ``qmv_fast`` (before MLX 0.32.4 N a multiple of 8; K of the block: 512 for
4/5-bit, 256 for 6/8-bit weights) or ``qmv`` traversal, transcribed in
``moe_verify_gather``, so row ``r`` of the output equals
``quantized_matmul(x[r:r+1])`` bit for bit.

A threadgroup computes one ``2 * RPS``-column output tile for ``ROWS`` rows:
each weight block is decoded once and applied to all of them, and every
(row, column) accumulator still sums its K blocks in qmv order and finishes
with the same ``simd_sum`` (qmv's lane layout per column does not depend on
how many columns a simdgroup owns or how many rows share the threadgroup).

``one_row_qmv`` runs the same tile for the one-row decode call itself, with
a narrower column tile than stock ``qmv_fast`` so more threadgroups stream
the weights; it replaces ``quantized_matmul`` bit for bit.
"""

from __future__ import annotations

import logging
from typing import Any, cast
from functools import cache

import mlx.core as mx
import mlx.nn as nn

from yunshu_engine.kernels import select

from .moe_verify_gather import (
    _BITS,
    ROW_BITS,
    _GROUP_SIZES,
    _HEADER,
    qmv_fast_layout,
)

logger = logging.getLogger(__name__)
_HALF = (mx.bfloat16, mx.float16)

# "q4" when loaded as omlx_q4 (load_variant sets it before this source runs); "q8" for the oMLX tree.
VARIANT = globals().get("VARIANT", "q8")

MAX_ROWS = 16 if VARIANT == "q4" else 8
# K values whose stock one-row call does not take the qmv traversal this file
# transcribes (MLX's small-K quad dispatch). mlx2 1436775 measured about 1e-4 of
# outputs differing at exactly K = 64 and 128 on MLX 0.32.4; those layers decline
# and take the per-row form, which is the one-row stock call itself and exact.
# Applied on every MLX version (a decline is always exact; admission is not).
if VARIANT != "q4":
    STOCK_QUAD_K = frozenset({64, 128})
# Output columns per simdgroup (qmv's own tile: a threadgroup owns 8).
_RPS = 4
# Verify projections run in a dependent chain, so latency wins: below this
# many tiles every row gets its own threadgroups (rows of a tile are adjacent
# in the grid and hit cache); wider outputs (the vocabulary head) share each
# weight pass between rows, up to this many per-lane input values.
_SHARED_ROWS_MIN_TILES = 2048
_ROW_VALUES_BUDGET = 32

# Per row this is qmv_fast_impl (FAST) or qmv_impl, exactly as
# moe_verify_gather runs them per (row, expert) pair; the row loop sits
# inside each K block so the block's weight bytes are fetched once. Columns
# past N (qmv's partial last tile) are skipped: each column's arithmetic does
# not depend on which tile computes it. ``ROW_EXACT_UNROLL`` precedes every
# row and column loop: empty, or a full unroll in the ``unrolled`` kernels
# (unrolling repeats each accumulator's steps in the same order).
_TILE_Q4 = r"""
// Tiny scale/bias arrays (N < 8) arrive in the constant address space, so
// their pointer type is a template parameter.
template <typename T, int K_SIZE, int N_OUT, int ROWS, int RPS, typename SP>
METAL_FUNC void row_exact_tile(
    const device T* x,
    const device uint32_t* w,
    SP scales,
    SP biases,
    device T* y,
    int tile,
    int row0,
    uint simd_gid,
    uint simd_lid) {
  constexpr bool PARTIAL = (N_OUT % (2 * RPS)) != 0;
  const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
  const int in_vec_size_g = K_SIZE / GS;
  const int out_row = tile * (2 * RPS) + int(simd_gid) * RPS;
  if (PARTIAL && out_row >= N_OUT) {
    return;
  }
  const int valid = PARTIAL ? min(RPS, N_OUT - out_row) : RPS;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * in_vec_size_w +
      int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  SP sc = scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  SP bs = biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* xp = x + row0 * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

  float result[ROWS][RPS];
  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS; i++) {
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      result[i][r] = 0;
    }
  }

  int k = 0;
  const int full_limit = FAST ? K_SIZE : K_SIZE - BLOCK_SIZE;
  for (; k < full_limit; k += BLOCK_SIZE) {
    float xs[ROWS][VALUES_PER_THREAD];
    float sums[ROWS];
    ROW_EXACT_UNROLL
    for (int i = 0; i < ROWS; i++) {
      sums[i] = load_vector<T>(xp + i * K_SIZE, xs[i]);
    }
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      if (PARTIAL && r >= valid) {
        break;
      }
      float wq[W_TERMS];
      decode_w(ws + r * in_vec_size_w, wq);
      float s = sc[r * in_vec_size_g];
      float b = bs[r * in_vec_size_g];
      ROW_EXACT_UNROLL
      for (int i = 0; i < ROWS; i++) {
        result[i][r] += s * wdot(wq, xs[i]) + sums[i] * b;
      }
    }
    ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sc += BLOCK_SIZE / GS;
    bs += BLOCK_SIZE / GS;
    xp += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      ROW_EXACT_UNROLL
      for (int i = 0; i < ROWS; i++) {
        float x_thread[VALUES_PER_THREAD];
        float sum = load_vector_safe<T>(xp + i * K_SIZE, x_thread, remaining);
        ROW_EXACT_UNROLL
        for (int r = 0; r < RPS; r++) {
          if (PARTIAL && r >= valid) {
            break;
          }
          const device uint8_t* wl = ws + r * in_vec_size_w;
          float s = sc[r * in_vec_size_g];
          float b = bs[r * in_vec_size_g];
          result[i][r] += qdot_n(wl, x_thread, s, b, sum, remaining);
        }
      }
    }
  }

  ROW_EXACT_UNROLL
  for (int i = 0; i < ROWS; i++) {
    ROW_EXACT_UNROLL
    for (int r = 0; r < RPS; r++) {
      if (PARTIAL && r >= valid) {
        break;
      }
      float v = simd_sum(result[i][r]);
      if (simd_lid == 0) {
        y[(row0 + i) * N_OUT + out_row + r] = static_cast<T>(v);
      }
    }
  }
}
"""
_TILE_OMLX = r"""
// Tiny scale/bias arrays (N < 8) arrive in the constant address space, so
// their pointer type is a template parameter.
template <typename T, int K_SIZE, int N_OUT, int ROWS, int RPS, typename SP>
METAL_FUNC void row_exact_tile(
    const device T* x,
    const device uint32_t* w,
    SP scales,
    SP biases,
    device T* y,
    int tile,
    int row0,
    uint simd_gid,
    uint simd_lid) {
  constexpr bool PARTIAL = (N_OUT % (2 * RPS)) != 0;
  const int in_vec_size_w = K_SIZE * BYTES_PER_PACK / PACK_FACTOR;
  const int in_vec_size_g = K_SIZE / GS;
  const int out_row = tile * (2 * RPS) + int(simd_gid) * RPS;
  if (PARTIAL && out_row >= N_OUT) {
    return;
  }
  const int valid = PARTIAL ? min(RPS, N_OUT - out_row) : RPS;

  const device uint8_t* ws = (const device uint8_t*)w + out_row * in_vec_size_w +
      int(simd_lid) * PACKS_PER_THREAD * BYTES_PER_PACK;
  SP sc = scales + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  SP bs = biases + out_row * in_vec_size_g + int(simd_lid) / SCALE_STEP_PER_THREAD;
  const device T* xp = x + row0 * K_SIZE + int(simd_lid) * VALUES_PER_THREAD;

  float result[ROWS][RPS];
  for (int i = 0; i < ROWS; i++) {
    for (int r = 0; r < RPS; r++) {
      result[i][r] = 0;
    }
  }

  int k = 0;
  const int full_limit = FAST ? K_SIZE : K_SIZE - BLOCK_SIZE;
  for (; k < full_limit; k += BLOCK_SIZE) {
    float xs[ROWS][VALUES_PER_THREAD];
    float sums[ROWS];
    for (int i = 0; i < ROWS; i++) {
      sums[i] = load_vector<T>(xp + i * K_SIZE, xs[i]);
    }
    for (int r = 0; r < RPS; r++) {
      if (PARTIAL && r >= valid) {
        break;
      }
      float wq[W_TERMS];
      decode_w(ws + r * in_vec_size_w, wq);
      float s = sc[r * in_vec_size_g];
      float b = bs[r * in_vec_size_g];
      for (int i = 0; i < ROWS; i++) {
        result[i][r] += s * wdot(wq, xs[i]) + sums[i] * b;
      }
    }
    ws += BLOCK_SIZE * BYTES_PER_PACK / PACK_FACTOR;
    sc += BLOCK_SIZE / GS;
    bs += BLOCK_SIZE / GS;
    xp += BLOCK_SIZE;
  }
  if (!FAST) {
    const int remaining = clamp(
        int(K_SIZE - k - int(simd_lid) * VALUES_PER_THREAD), 0, VALUES_PER_THREAD);
    if (remaining > 0) {
      for (int i = 0; i < ROWS; i++) {
        float x_thread[VALUES_PER_THREAD];
        float sum = load_vector_safe<T>(xp + i * K_SIZE, x_thread, remaining);
        for (int r = 0; r < RPS; r++) {
          if (PARTIAL && r >= valid) {
            break;
          }
          const device uint8_t* wl = ws + r * in_vec_size_w;
          float s = sc[r * in_vec_size_g];
          float b = bs[r * in_vec_size_g];
          result[i][r] += qdot_n(wl, x_thread, s, b, sum, remaining);
        }
      }
    }
  }

  for (int i = 0; i < ROWS; i++) {
    for (int r = 0; r < RPS; r++) {
      if (PARTIAL && r >= valid) {
        break;
      }
      float v = simd_sum(result[i][r]);
      if (simd_lid == 0) {
        y[(row0 + i) * N_OUT + out_row + r] = static_cast<T>(v);
      }
    }
  }
}
"""
_TILE = _TILE_Q4 if VARIANT == "q4" else _TILE_OMLX

_SOURCE = r"""
    row_exact_tile<T, K_SIZE, N_SIZE, ROWS, RPS>(
        x, w, scales, biases, y,
        int(threadgroup_position_in_grid.z),
        int(threadgroup_position_in_grid.y) * ROWS,
        simdgroup_index_in_threadgroup,
        thread_index_in_simdgroup);
"""


def _group_source(count: int) -> str:
    """Same-input projections in one launch: the tile axis walks each
    projection's tiles in turn, and every projection writes its own output."""
    lines = [
        "    const int tile = int(threadgroup_position_in_grid.z);",
        "    const int row0 = int(threadgroup_position_in_grid.y) * ROWS;",
        "    const uint sg = simdgroup_index_in_threadgroup;",
        "    const uint sl = thread_index_in_simdgroup;",
        "    int start = 0;",
    ]
    for i in range(count):
        lines += [
            f"    constexpr int TILES_{i} = (N_{i} + 2 * RPS - 1) / (2 * RPS);",
            f"    if (tile < start + TILES_{i}) {{",
            f"      row_exact_tile<T, K_SIZE, N_{i}, ROWS, RPS>(",
            f"          x, w{i}, scales{i}, biases{i}, y{i}, tile - start, row0, sg, sl);",
            "      return;",
            "    }",
            f"    start += TILES_{i};",
        ]
    return "\n".join(lines) + "\n"


# qmv's ``qdot`` split in two: the weight terms of a full pack run are decoded
# once per K block and output column, then every row accumulates them against
# its own inputs. Each term and each accumulation step is qdot's, in qdot's
# order (the 5/6-bit runs cover at most two packs, so qdot's cumulative
# pointer steps are the 8i/5i and 4i/3i offsets used here).
_DECODED_DOT = r"""
constant constexpr int W_TERMS = (BITS == 5) ? 12 * VALUES_PER_THREAD / 8
    : ((BITS == 3) ? 10 * VALUES_PER_THREAD / 8
    : ((BITS == 6) ? 6 * VALUES_PER_THREAD / 4 : VALUES_PER_THREAD));

inline void decode_w(const device uint8_t* w, thread float* wq) {
  if (BITS == 2) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      wq[4 * i] = w[i] & 0x03;
      wq[4 * i + 1] = w[i] & 0x0c;
      wq[4 * i + 2] = w[i] & 0x30;
      wq[4 * i + 3] = w[i] & 0xc0;
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VALUES_PER_THREAD / 8; i++) {
      const device uint8_t* wb = w + 3 * i;
      thread float* wv = wq + 10 * i;
      wv[0] = wb[0] & 0x07;
      wv[1] = wb[0] & 0x38;
      wv[2] = wb[0] & 0xc0;
      wv[3] = wb[1] & 0x01;
      wv[4] = wb[1] & 0x0e;
      wv[5] = wb[1] & 0x70;
      wv[6] = wb[1] & 0x80;
      wv[7] = wb[2] & 0x03;
      wv[8] = wb[2] & 0x1c;
      wv[9] = wb[2] & 0xe0;
    }
  } else if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      wq[4 * i] = ws[i] & 0x000f;
      wq[4 * i + 1] = ws[i] & 0x00f0;
      wq[4 * i + 2] = ws[i] & 0x0f00;
      wq[4 * i + 3] = ws[i] & 0xf000;
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD / 8; i++) {
      const device uint8_t* wb = w + 5 * i;
      thread float* wv = wq + 12 * i;
      wv[0] = wb[0] & 0x1f;
      wv[1] = wb[0] & 0xe0;
      wv[2] = wb[1] & 0x3;
      wv[3] = wb[1] & 0x7c;
      wv[4] = wb[1] & 0x80;
      wv[5] = wb[2] & 0xf;
      wv[6] = wb[2] & 0xf0;
      wv[7] = wb[3] & 0x1;
      wv[8] = wb[3] & 0x3e;
      wv[9] = wb[3] & 0xc0;
      wv[10] = wb[4] & 0x7;
      wv[11] = wb[4] & 0xf8;
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      const device uint8_t* wb = w + 3 * i;
      thread float* wv = wq + 6 * i;
      wv[0] = wb[0] & 0x3f;
      wv[1] = wb[0] & 0xc0;
      wv[2] = wb[1] & 0x0f;
      wv[3] = wb[1] & 0xf0;
      wv[4] = wb[2] & 0x03;
      wv[5] = wb[2] & 0xfc;
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      wq[i] = w[i];
    }
  }
}

inline float wdot(const thread float* wq, const thread float* x) {
  float accum = 0;
  if (BITS == 2) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      accum +=
          (x[4 * i] * wq[4 * i] + x[4 * i + 1] * wq[4 * i + 1] +
           x[4 * i + 2] * wq[4 * i + 2] + x[4 * i + 3] * wq[4 * i + 3]);
    }
  } else if (BITS == 3) {
    for (int i = 0; i < VALUES_PER_THREAD / 8; i++) {
      const thread float* xv = x + 8 * i;
      const thread float* wv = wq + 10 * i;
      accum += wv[0] * xv[0];
      accum += wv[1] * xv[1];
      accum += wv[2] * xv[2];
      accum += wv[3] * (xv[2] * 256.0f);
      accum += wv[4] * xv[3];
      accum += wv[5] * xv[4];
      accum += wv[6] * xv[5];
      accum += wv[7] * (xv[5] * 256.0f);
      accum += wv[8] * xv[6];
      accum += wv[9] * xv[7];
    }
  } else if (BITS == 4) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      accum +=
          (x[4 * i] * wq[4 * i] + x[4 * i + 1] * wq[4 * i + 1] +
           x[4 * i + 2] * wq[4 * i + 2] + x[4 * i + 3] * wq[4 * i + 3]);
    }
  } else if (BITS == 5) {
    for (int i = 0; i < VALUES_PER_THREAD / 8; i++) {
      const thread float* xv = x + 8 * i;
      const thread float* wv = wq + 12 * i;
      accum += wv[0] * xv[0];
      accum += wv[1] * xv[1];
      accum += wv[2] * (xv[1] * 256.0f);
      accum += wv[3] * xv[2];
      accum += wv[4] * xv[3];
      accum += wv[5] * (xv[3] * 256.0f);
      accum += wv[6] * xv[4];
      accum += wv[7] * (xv[4] * 256.0f);
      accum += wv[8] * xv[5];
      accum += wv[9] * xv[6];
      accum += wv[10] * (xv[6] * 256.0f);
      accum += wv[11] * xv[7];
    }
  } else if (BITS == 6) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      const thread float* xv = x + 4 * i;
      const thread float* wv = wq + 6 * i;
      accum += wv[0] * xv[0];
      accum += wv[1] * xv[1];
      accum += wv[2] * (xv[1] * 256.0f);
      accum += wv[3] * xv[2];
      accum += wv[4] * (xv[2] * 256.0f);
      accum += wv[5] * xv[3];
    }
  } else if (BITS == 8) {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      accum += x[i] * wq[i];
    }
  }
  return accum;
}
"""


# mxfp4 / mxfp8 (MLX fp_quantized.h ``fp_qmv_fast``): per pack the weights are
# dequantized by the same fp4 / fp8 conversions, each K block adds
# ``scale * qdot`` (e8m0 scale, no bias term). Only the fast layout (K a multiple
# of the 256 / 512 block) is transcribed; other K decline to the per-row form.
_FP_HEADER = r"""
using namespace metal;

constant constexpr int SIMD_SIZE = 32;
constant constexpr int BITS = __BITS__;
constant constexpr int GS = __GS__;
constant constexpr int FAST = 1;
constant constexpr int PACK_FACTOR = 32 / BITS;
constant constexpr int BYTES_PER_PACK = 4;
constant constexpr int PACKS_PER_THREAD = 2;
constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;
constant constexpr int BLOCK_SIZE = VALUES_PER_THREAD * SIMD_SIZE;
constant constexpr int SCALE_STEP_PER_THREAD = GS / VALUES_PER_THREAD;
constant constexpr int W_TERMS = VALUES_PER_THREAD;

struct fp8_e4m3 {
  operator half() thread {
    uint16_t v = bits & 127;
    uint16_t sign_bit = ((uint16_t)((bits >> 7) & 1)) << 15;
    uint16_t u = (v << 7) | (((v + 1) >> 7) << 14) | sign_bit;
    half converted = as_type<half>(u);
    return converted * 256.0;
  }
  operator float() thread {
    return static_cast<float>(this->operator half());
  }
  uint8_t bits;
};

struct fp8_e8m0 {
  operator float() thread {
    uint32_t out = (bits == 0)
        ? 0x400000
        : (bits == 0xFF ? 0x7FC00000 : (static_cast<uint16_t>(bits) << 23));
    return as_type<float>(out);
  }
  uint8_t bits;
};

struct fp4_e2m1 {
  operator half() thread {
    half converted = as_type<half>(ushort((bits & 7) << 9));
    converted *= 16384.0;
    return bits & 8 ? -converted : converted;
  }
  operator float() thread {
    return static_cast<float>(this->operator half());
  }
  uint8_t bits;
};

inline float dq8(uint8_t x) { return float(*(thread fp8_e4m3*)(&x)); }
inline float dq4(uint8_t x) { return float(*(thread fp4_e2m1*)(&x)); }
inline float scale_f(uint8_t s) { return float(*(thread fp8_e8m0*)(&s)); }

template <typename T>
inline float load_vector(const device T* x, thread float* x_thread) {
  for (int i = 0; i < VALUES_PER_THREAD; i++) {
    x_thread[i] = x[i];
  }
  return 0;
}

// The tile's non-FAST tail is dead code here (FAST == 1).
template <typename T>
inline float load_vector_safe(const device T* x, thread float* x_thread, int N) {
  return 0;
}
inline float qdot_n(const device uint8_t* w, const thread float* x_thread,
    float scale, float bias, float sum, int N) {
  return 0;
}

inline void decode_w(const device uint8_t* w, thread float* wq) {
  if (BITS == 4) {
    const device uint16_t* ws = (const device uint16_t*)w;
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      wq[4 * i] = dq4(ws[i]);
      wq[4 * i + 1] = dq4(ws[i] >> 4);
      wq[4 * i + 2] = dq4(ws[i] >> 8);
      wq[4 * i + 3] = dq4(ws[i] >> 12);
    }
  } else {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      wq[i] = dq8(w[i]);
    }
  }
}

inline float wdot(const thread float* wq, const thread float* x) {
  float accum = 0;
  if (BITS == 4) {
    for (int i = 0; i < VALUES_PER_THREAD / 4; i++) {
      accum +=
          (x[4 * i] * wq[4 * i] + x[4 * i + 1] * wq[4 * i + 1] +
           x[4 * i + 2] * wq[4 * i + 2] + x[4 * i + 3] * wq[4 * i + 3]);
    }
  } else {
    for (int i = 0; i < VALUES_PER_THREAD; i++) {
      accum += x[i] * wq[i];
    }
  }
  return accum;
}
"""
_FP_TILE = (
    _TILE_OMLX.replace(
        "result[i][r] += s * wdot(wq, xs[i]) + sums[i] * b;",
        "result[i][r] += s * wdot(wq, xs[i]);",
    )
    .replace("float s = sc[r * in_vec_size_g];\n      float b", "float s = scale_f(sc[r * in_vec_size_g]);\n      float b", 1)
)
assert "scale_f" in _FP_TILE and "sums[i] * b" not in _FP_TILE


# Fully unrolled tiles hold every (row, column) accumulator and every row's
# input values in registers. On the M5 Ultra (MLX 0.32.2) compiler, tiles
# past this envelope came out with wrong bits (32 or more accumulators; 7 or
# 8 rows of 16 values at 4 bits), so unrolled launches stay inside it.
UNROLLED_ACCUMULATORS = 16
UNROLLED_ROW_VALUES = 80


def unrolled_tile_ok(bits: int, rps: int, rows_per_group: int) -> bool:
    """Whether the unrolled ``qmv_fast`` tile runs ``rps`` columns x
    ``rows_per_group`` rows per simdgroup inside the envelope above."""
    return (
        rps * rows_per_group <= UNROLLED_ACCUMULATORS
        and rows_per_group * _values_per_thread(bits, True) <= UNROLLED_ROW_VALUES
    )


# The envelope above was measured on one GPU generation; another compiler or
# GPU can still get a tile inside it wrong (an M3 Ultra did at 4-bit gs64:
# whole rows off, not rounding). So the first launch of each unrolled shape
# is checked on the running GPU against stock one-row ``quantized_matmul`` of
# the same weights on a fixed input; a shape with any differing bit runs the
# rolled tile (same arithmetic, same geometry) from then on. Verdicts are per
# compiled shape: the bug is in code generation, not in the weight values.
_UNROLLED_VERDICTS: dict = {}


def unrolled_tile_verified(shape: tuple, run, weights: list, bits: int, group_size: int, rows: int, k: int, dtype) -> bool:
    """Whether the unrolled launch ``shape`` (a hashable key of every template
    parameter) matches stock one-row ``quantized_matmul`` bit for bit.
    ``run(x)`` launches it on ``x`` [rows, k] and returns one output per
    ``(weight, scales, biases)`` of ``weights``; checked once per shape."""
    verdict = _UNROLLED_VERDICTS.get(shape)
    if verdict is None:
        x = (mx.random.normal((rows, k), key=mx.random.key(rows)) * 0.5).astype(dtype)
        got = run(x)
        want = [
            mx.concatenate(
                [
                    mx.quantized_matmul(
                        x[r : r + 1], w, scales=s, biases=b,
                        transpose=True, group_size=group_size, bits=bits,
                    )
                    for r in range(rows)
                ]
            )
            for w, s, b in weights
        ]
        mx.eval(got, want)
        verdict = _UNROLLED_VERDICTS[shape] = all(
            mx.array_equal(a.reshape(b.shape), b).item() for a, b in zip(got, want)
        )
        if not verdict:
            logger.warning(
                "row-exact unrolled tile %s differs from one-row quantized_matmul "
                "on this GPU; it runs the rolled tile instead",
                shape,
            )
    return verdict


def _header(bits: int, group_size: int, fast: bool, unrolled: bool = False) -> str:
    unroll = '_Pragma("clang loop unroll(full)")' if unrolled else ""
    prefix = f"#define ROW_EXACT_UNROLL {unroll}\n" if VARIANT == "q4" else ""
    return (
        prefix
        + (_HEADER + _DECODED_DOT + _TILE)
        .replace("__BITS__", str(bits))
        .replace("__GS__", str(group_size))
        .replace("__FAST__", "1" if fast else "0")
    )


@cache
def _fp_kernel(bits: int, group_size: int):
    header = _FP_HEADER.replace("__BITS__", str(bits)).replace("__GS__", str(group_size)) + _FP_TILE
    return mx.fast.metal_kernel(
        name=f"omlx_row_exact_qmv_fp{bits}_gs{group_size}",
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        header=header,
        source=_SOURCE,
    )


_FP_MODES = {"mxfp4": 4, "mxfp8": 8}


@cache
def _kernel(bits: int, group_size: int, fast: bool, unrolled: bool = False):
    return mx.fast.metal_kernel(
        name=f"omlx_row_exact_qmv_b{bits}_gs{group_size}_{int(fast)}" + ("_u" if unrolled else ""),
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        header=_header(bits, group_size, fast, unrolled),
        source=_SOURCE,
    )


@cache
def _group_kernel(bits: int, group_size: int, fast: bool, count: int, unrolled: bool = False):
    inputs = ["x"]
    for i in range(count):
        inputs += [f"w{i}", f"scales{i}", f"biases{i}"]
    return mx.fast.metal_kernel(
        name=f"omlx_row_exact_qmv_group{count}_b{bits}_gs{group_size}_{int(fast)}"
        + ("_u" if unrolled else ""),
        input_names=inputs,
        output_names=[f"y{i}" for i in range(count)],
        header=_header(bits, group_size, fast, unrolled),
        source=_group_source(count),
    )


def _values_per_thread(bits: int, fast: bool) -> int:
    pack = 8 if bits in (3, 5) else (4 if bits == 6 else 32 // bits)
    return pack * (2 if fast and bits > 2 else 1)


_OP = f"qmv.row.{VARIANT}"  # the two trees (q8 / q4) differ in MAX_ROWS and STOCK_QUAD_K: one op each


def _fp_rule(shape, dtype, quant, device, *, linear, **extra):
    bits, group_size = linear.bits, linear.group_size
    if _FP_MODES.get(getattr(linear, "mode", "")) != bits:
        return "mode"
    if group_size != 32:
        return "group"
    if linear.biases is not None:
        return "biases"
    if dtype not in _HALF:
        return "dtype"
    if linear.scales.dtype != mx.uint8:
        return "scale-dtype"
    n = int(linear.weight.shape[0])
    k = int(linear.scales.shape[-1]) * group_size
    if not qmv_fast_layout(k, n, bits):  # K % 256 (mxfp8) / 512 (mxfp4), the fast layout fp_qmv_fast transcribes
        return "layout"
    if shape[-1] != k:
        return "k-mismatch"
    if VARIANT != "q4" and k in STOCK_QUAD_K:
        return "quad-k"
    return None


def _kernel_rule(shape, dtype, quant, device, *, linear, **extra):
    bits, group_size = linear.bits, linear.group_size
    mode = getattr(linear, "mode", "affine")
    if mode in _FP_MODES:
        why = _fp_rule(shape, dtype, quant, device, linear=linear)
        return None if why is None else "fp-" + why
    if mode != "affine":
        return "mode"
    if bits not in ROW_BITS:
        return "bits"
    if group_size not in _GROUP_SIZES:
        return "group"
    if linear.biases is None:
        return "biases"
    if dtype not in _HALF:
        return "dtype"
    if linear.scales.dtype != dtype or linear.biases.dtype != dtype:
        return "param-dtype"
    n = int(linear.weight.shape[0])
    k = int(linear.scales.shape[-1]) * group_size
    fast = qmv_fast_layout(k, n, bits)
    if not (fast or bits not in (2, 3)):  # 2/3-bit transcribe qmv_fast only
        return "layout"
    if shape[-1] != k:
        return "k-mismatch"
    if k % 8:
        return "k-tile"
    if VARIANT != "q4" and k in STOCK_QUAD_K:
        return "quad-k"
    if group_size % _values_per_thread(bits, fast):
        return "group-vec"
    return None


select.register(_OP, "kernel", _kernel_rule)


select.register(_OP, "fp", _fp_rule)


def _launch_geometry(bits: int, fast: bool, n: int, rows: int) -> tuple[int, int]:
    """(rows per threadgroup, output columns per simdgroup) for one launch."""
    if (n + 2 * _RPS - 1) // (2 * _RPS) < _SHARED_ROWS_MIN_TILES:
        return 1, _RPS
    limit = _ROW_VALUES_BUDGET // _values_per_thread(bits, fast)
    rows_per_group = next((d for d in range(min(rows, limit), 1, -1) if rows % d == 0), 1)
    return rows_per_group, _RPS


class _Plan:
    """Static launch parameters of one (linear, row count, dtype) shape."""

    __slots__ = ("kernel", "template", "grid", "output_shapes", "output_dtypes", "bias")

    def __init__(self, linear: nn.QuantizedLinear, x: mx.array, rows: int):
        k = int(x.shape[-1])
        n = int(linear.weight.shape[0])
        bits = int(linear.bits)
        fast = qmv_fast_layout(k, n, bits)
        rows_per_group, rps = _launch_geometry(bits, fast, n, rows)
        fp = getattr(linear, "mode", "affine") in _FP_MODES
        self.kernel = _fp_kernel(bits, int(linear.group_size)) if fp else _kernel(bits, int(linear.group_size), fast)
        self.template = [
            ("T", x.dtype),
            ("K_SIZE", k),
            ("N_SIZE", n),
            ("ROWS", rows_per_group),
            ("RPS", rps),
        ]
        self.grid = (32, 2 * (rows // rows_per_group), (n + 2 * rps - 1) // (2 * rps))
        self.output_shapes = [(rows, n)]
        self.output_dtypes = [x.dtype]
        self.bias = "bias" in linear


def _plan(linear: nn.QuantizedLinear, x: mx.array, rows: int) -> _Plan | None:
    # Plans live on the module, so they die with it; weights are read per call.
    plans = linear.__dict__.get("_omlx_row_exact_plans")
    if plans is None:
        plans = {}
        object.__setattr__(linear, "_omlx_row_exact_plans", plans)
    key = (rows, x.dtype, x.shape[-1])
    if key not in plans:
        supported = rows <= MAX_ROWS and select.accepts(_OP, "kernel", x.shape, x.dtype, None, linear=linear)
        plans[key] = _Plan(linear, x, rows) if supported else None
    return cast("_Plan | None", plans[key])


def _note_per_row(linear: nn.QuantizedLinear, x: mx.array, rows: int) -> None:
    """Counted: a call the row-exact kernel does not take, which runs one launch per row."""
    from yunshu_engine import fallbacks

    reason = "rows" if rows > MAX_ROWS else "layout"
    fallbacks.record(
        f"row_exact_qmv_{reason}",
        lambda: f"rows={rows} bits={getattr(linear, 'bits', None)} group={getattr(linear, 'group_size', None)} "
        f"mode={getattr(linear, 'mode', 'affine')} dtype={x.dtype} K={x.shape[-1]}: one launch per row",
    )


# MLX's small-K one-row path (``qmv_quad``): K in {64, 128}, power-of-two bits, no global scale. A quadgroup of 4 lanes
# owns one output column, each lane takes K / 4 inputs, the 8 columns a quadgroup owns share one input load, and the
# lanes combine with ``quad_sum``. The tile is row independent (the grid's x axis is the row), so running it over
# ``rows`` rows gives row r the bits of ``quantized_matmul(x[r:r+1])``; no other transcribed traversal does.
_QUAD_BITS = (4, 8)
_QUAD_COLS = 64  # 8 quadgroups x 8 results
QUAD_STATS = {"calls": 0}

_QUAD_SOURCE = r"""
    const int row = int(threadgroup_position_in_grid.x);
    const uint lane = thread_index_in_simdgroup;
    const int quad_gid = int(lane) / 4;
    const int quad_lid = int(lane) % 4;
    constexpr int D = K_SIZE;
    constexpr int PPT = VALUES_PER_THREAD / PACK_FACTOR;
    constexpr int IN_W = D / PACK_FACTOR;
    constexpr int IN_G = D / GS;
    const int out_row = int(threadgroup_position_in_grid.y) * 64 + quad_gid;
    const device uint32_t* wp = w + out_row * IN_W + quad_lid * PPT;
    const device T* sp = scales + out_row * IN_G + quad_lid / SCALE_STEP_PER_THREAD;
    const device T* bp = biases + out_row * IN_G + quad_lid / SCALE_STEP_PER_THREAD;
    const device T* xp = x + row * D + quad_lid * VALUES_PER_THREAD;
    float x_thread[VALUES_PER_THREAD];
    float result[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    float sum = load_vector<T>(xp, x_thread);
    for (int r = 0; r < 8; r++) {
      auto wl = (const device uint8_t*)(wp + r * IN_W * 8);
      float s = sp[r * IN_G * 8];
      float b = bp[r * IN_G * 8];
      if (r * 8 + out_row < N_SIZE) {
        result[r] += qdot_n(wl, x_thread, s, b, sum, VALUES_PER_THREAD);
      }
    }
    for (int r = 0; r < 8; r++) {
      result[r] = quad_sum(result[r]);
      if (quad_lid == 0 && r * 8 + out_row < N_SIZE) {
        y[row * N_SIZE + out_row + r * 8] = static_cast<T>(result[r]);
      }
    }
"""


def _quad_header(bits: int, group_size: int, k: int) -> str:
    text = _HEADER.replace(
        "constant constexpr int VALUES_PER_THREAD = PACK_FACTOR * PACKS_PER_THREAD;",
        f"constant constexpr int VALUES_PER_THREAD = {k // 4};",
    )
    assert f"VALUES_PER_THREAD = {k // 4};" in text
    return text.replace("__BITS__", str(bits)).replace("__GS__", str(group_size)).replace("__FAST__", "0")


@cache
def _quad_kernel(bits: int, group_size: int, k: int):
    return mx.fast.metal_kernel(
        name=f"omlx_row_exact_quad_b{bits}_gs{group_size}_k{k}",
        input_names=["x", "w", "scales", "biases"],
        output_names=["y"],
        header=_quad_header(bits, group_size, k),
        source=_QUAD_SOURCE,
    )


def _quad_rule(shape, dtype, quant, device, **extra):
    bits, group_size, mode, has_biases, scale_dtype = quant
    k = shape[0]
    if VARIANT == "q4":
        return "variant"
    if k not in STOCK_QUAD_K:
        return "k"
    if mode != "affine":
        return "mode"
    if bits not in _QUAD_BITS:
        return "bits"
    if group_size not in _GROUP_SIZES:
        return "group"
    if not has_biases:
        return "biases"
    if dtype not in _HALF:
        return "dtype"
    if scale_dtype != dtype:
        return "scale-dtype"
    if group_size % (k // 4):
        return "group-k"
    return None


select.register(_OP, "quad", _quad_rule)


def quad_linear(linear: nn.QuantizedLinear, flat: mx.array) -> mx.array:
    """``linear`` over ``flat`` [rows, K] on the quad tile (call only after the ``quad-linear`` rule accepts)."""
    QUAD_STATS["calls"] += 1
    rows, k = int(flat.shape[0]), int(flat.shape[1])
    n = int(linear.weight.shape[0])
    kernel = _quad_kernel(int(linear.bits), int(linear.group_size), k)
    return cast(
        mx.array,
        kernel(
            inputs=[flat, linear.weight, linear.scales, linear.biases],
            template=[("T", flat.dtype), ("K_SIZE", k), ("N_SIZE", n)],
            grid=(32 * rows, (n + _QUAD_COLS - 1) // _QUAD_COLS, 1),
            threadgroup=(32, 1, 1),
            output_shapes=[(rows, n)],
            output_dtypes=[flat.dtype],
        )[0],
    )


def _quad_linear_rule(shape, dtype, quant, device, *, linear, **extra):
    if VARIANT == "q4":  # no STOCK_QUAD_K in the q4 tree: its stock one-row call takes the qmv traversal at every K
        return "variant"
    if getattr(linear, "biases", None) is None:
        return "biases"
    k = shape[-1]
    if k not in STOCK_QUAD_K:
        return "k"
    why = _quad_rule(
        (k,),
        dtype,
        (int(linear.bits), int(linear.group_size), getattr(linear, "mode", "affine"), True, linear.scales.dtype),
        device,
    )
    if why is not None:
        return "quad-" + why
    if int(linear.scales.shape[-1]) * int(linear.group_size) != k:
        return "k-mismatch"
    return None


select.register(_OP, "quad-linear", _quad_linear_rule)


def row_supported(linear: nn.QuantizedLinear, x: mx.array) -> bool:
    """Whether ``quantized_linear`` runs one shared kernel for this layer: the qmv traversal, or the quad tile at K 64/128.

    The group and one-row kernels (and ``_plan``) transcribe qmv only, so they still decline K in STOCK_QUAD_K; a
    quad-K layer reaches the quad tile through ``quantized_linear`` (per projection; no fused group, no gain to fuse)."""
    return select.accepts(_OP, "kernel", x.shape, x.dtype, None, linear=linear) or (
        VARIANT != "q4" and select.accepts(_OP, "quad-linear", x.shape, x.dtype, None, linear=linear)
    )


def quantized_linear(linear: nn.QuantizedLinear, x: mx.array) -> mx.array:
    """``linear(x)`` for ``x`` of shape [..., K], each row with one-row arithmetic.

    Layouts the kernel does not cover (non-affine modes, other bit widths or
    group sizes, more than MAX_ROWS rows) run one stock one-row call per row,
    which is the serial decode call itself.
    """
    lead = x.shape[:-1]
    rows = 1
    for size in lead:
        rows *= size
    if rows <= 1:
        return cast(mx.array, linear(x))
    flat = x.reshape(rows, x.shape[-1])
    if VARIANT != "q4" and select.accepts(_OP, "quad-linear", x.shape, x.dtype, None, linear=linear):
        y = quad_linear(linear, flat)
        if "bias" in linear:
            y = y + linear["bias"]
        return cast(mx.array, y.reshape(*lead, -1))
    plan = _plan(linear, x, rows)
    if plan is None:
        _note_per_row(linear, x, rows)
        y = mx.concatenate([linear(flat[r : r + 1][None])[0] for r in range(rows)], axis=0)
        return y.reshape(*lead, -1)
    y = plan.kernel(
        inputs=[flat, linear.weight, linear.scales, linear.scales if linear.biases is None else linear.biases],
        template=plan.template,
        grid=plan.grid,
        threadgroup=(32, 2, 1),
        output_shapes=plan.output_shapes,
        output_dtypes=plan.output_dtypes,
    )[0]
    if plan.bias:
        y = y + linear["bias"]
    return cast(mx.array, y.reshape(*lead, -1))


class _GroupPlan:
    """Static launch parameters of one same-input projection group."""

    __slots__ = ("kernel", "template", "grid", "output_shapes", "output_dtypes")

    def __init__(self, linears, x: mx.array, rows: int, geometry=None):
        k = int(x.shape[-1])
        sizes = [int(linear.weight.shape[0]) for linear in linears]
        first = linears[0]
        bits = int(first.bits)
        fast = qmv_fast_layout(k, sizes[0], bits)
        rows_per_group, rps, unrolled = geometry or (
            *_launch_geometry(bits, fast, max(sizes), rows),
            False,
        )
        self.kernel = _group_kernel(bits, int(first.group_size), fast, len(linears), unrolled)
        self.template = [("T", x.dtype), ("K_SIZE", k)]
        self.template += [(f"N_{i}", n) for i, n in enumerate(sizes)]
        self.template += [("ROWS", rows_per_group), ("RPS", rps)]
        tiles = sum((n + 2 * rps - 1) // (2 * rps) for n in sizes)
        self.grid = (32, 2 * (rows // rows_per_group), tiles)
        self.output_shapes = [(rows, n) for n in sizes]
        self.output_dtypes = [x.dtype] * len(sizes)

    def launch(self, linears, x: mx.array) -> list:
        """The group's outputs for ``x`` of shape [rows, K]."""
        inputs = [x]
        for linear in linears:
            inputs += [linear.weight, linear.scales, linear.biases]
        return cast(list, self.kernel(
            inputs=inputs,
            template=self.template,
            grid=self.grid,
            threadgroup=(32, 2, 1),
            output_shapes=self.output_shapes,
            output_dtypes=self.output_dtypes,
        ))


def _group_plan(linears, x: mx.array, rows: int, geometry=None) -> _GroupPlan | None:
    first = linears[0]
    plans = first.__dict__.get("_omlx_row_exact_plans")
    if plans is None:
        plans = {}
        object.__setattr__(first, "_omlx_row_exact_plans", plans)
    key = (tuple(id(linear) for linear in linears), rows, x.dtype, x.shape[-1], geometry)
    if key not in plans:
        k = int(x.shape[-1])
        fast = [
            qmv_fast_layout(k, int(linear.weight.shape[0]), int(linear.bits))
            for linear in linears
        ]
        grouped = (
            rows <= MAX_ROWS
            and all(fast) == any(fast)
            and all(
                isinstance(linear, nn.QuantizedLinear)
                and linear.bits == first.bits
                and linear.group_size == first.group_size
                and "bias" not in linear
                and select.accepts(_OP, "kernel", x.shape, x.dtype, None, linear=linear)
                for linear in linears
            )
            and (
                geometry is None
                or rows % geometry[0] == 0
                and (not geometry[2] or unrolled_tile_ok(first.bits, geometry[1], geometry[0]))
            )
        )
        plan = _GroupPlan(linears, x, rows, geometry) if grouped else None
        if plan is not None and geometry is not None and geometry[2]:
            k = int(x.shape[-1])
            shape = (
                "group", int(first.bits), int(first.group_size), fast[0], k,
                tuple(int(linear.weight.shape[0]) for linear in linears),
                rows, geometry[0], geometry[1], x.dtype,
            )
            weights = [(linear.weight, linear.scales, linear.biases) for linear in linears]
            if not unrolled_tile_verified(
                shape, lambda probe: plan.launch(linears, probe), weights,
                int(first.bits), int(first.group_size), rows, k, x.dtype,
            ):
                plan = _GroupPlan(linears, x, rows, (geometry[0], geometry[1], False))
        # the linears beside their ids: none of the key's addresses can be given to another projection
        plans[key] = (tuple(linears), plan)
    return cast("_GroupPlan | None", plans[key][1])


def quantized_linears(linears, x: mx.array) -> tuple:
    """``tuple(linear(x) for linear in linears)`` with one-row arithmetic per
    row, in a single launch when the projections share their quantization."""
    lead = x.shape[:-1]
    rows = 1
    for size in lead:
        rows *= size
    plan = _group_plan(linears, x, rows) if 1 < rows and 1 < len(linears) <= 4 else None
    if plan is None:
        return tuple(quantized_linear(linear, x) for linear in linears)
    outputs = plan.launch(linears, x.reshape(rows, x.shape[-1]))
    return tuple(y.reshape(*lead, -1) for y in outputs)


def quantized_linears_tiled(
    linears, x: mx.array, rows_per_group: int, rps: int, unrolled: bool = False
):
    """``quantized_linears`` in one launch for 1..MAX_ROWS rows on an explicit
    tile: each threadgroup applies ``2 * rps`` output columns to
    ``rows_per_group`` rows, on the unrolled tile if ``unrolled`` (inside
    ``unrolled_tile_ok``). Every tile gives each row its one-row ``qmv`` bits
    (at one row, stock ``quantized_matmul``'s); None where the group kernel
    does not take these projections."""
    lead = x.shape[:-1]
    rows = 1
    for size in lead:
        rows *= size
    plan = _group_plan(tuple(linears), x, rows, (rows_per_group, rps, unrolled))
    if plan is None:
        return None
    outputs = plan.launch(linears, x.reshape(rows, x.shape[-1]))
    return tuple(y.reshape(*lead, -1) for y in outputs)


class OneRowQmv:
    """``mx.quantized_matmul`` of one row on a ``qmv_fast`` shape, bit for bit.

    Stock one-row ``quantized_matmul`` runs ``qmv_fast`` with 8 output columns
    per threadgroup (4 per simdgroup). A column's arithmetic (its lanes' K-block
    accumulation and the closing ``simd_sum``) does not depend on how many
    columns its simdgroup owns, so the same tile kernel with ``2 * rps``
    columns per threadgroup gives the same bits with more threadgroups in
    flight. At the Qwen4 GDN decode projections (1x2560 -> 16480 6-bit and
    1x6144 -> 2560 5-bit) that runs nearer the DRAM floor than the stock
    kernel, whose launch geometry is fixed.
    """

    __slots__ = ("_kernel", "_weights", "_template", "_grid", "_n", "_dtype")

    def __init__(self, weight, scales, biases, bits, group_size, dtype, rps):
        n = int(weight.shape[0])
        k = int(scales.shape[-1]) * group_size
        self._kernel = _kernel(bits, group_size, True)
        self._weights = (weight, scales, biases)
        self._template = [
            ("T", dtype),
            ("K_SIZE", k),
            ("N_SIZE", n),
            ("ROWS", 1),
            ("RPS", rps),
        ]
        self._grid = (32, 2, n // (2 * rps))
        self._n = n
        self._dtype = dtype

    def __call__(self, x: mx.array) -> mx.array:
        """``x`` is one row ``[..., K]`` of the planned dtype."""
        return cast(mx.array, self._kernel(
            inputs=[x, *self._weights],
            template=self._template,
            grid=self._grid,
            threadgroup=(32, 2, 1),
            output_shapes=[(*x.shape[:-1], self._n)],
            output_dtypes=[self._dtype],
        )[0])


def _qmv_fast_layout(weight, scales, biases, bits, group_size, mode, dtype, rps) -> bool:
    """Stock one-row ``quantized_matmul`` runs ``qmv_fast`` on this layout
    (``qmv_fast_layout``) and ``2 * rps`` divides N."""
    if (
        mode != "affine"
        or bits not in _BITS
        or group_size not in _GROUP_SIZES
        or biases is None
        or dtype not in (mx.bfloat16, mx.float16, mx.float32)
        or weight.dtype != mx.uint32
        or weight.ndim != 2
        or scales.dtype != dtype
        or biases.dtype != dtype
        or scales.shape != biases.shape
    ):
        return False
    n = int(weight.shape[0])
    k = int(scales.shape[-1]) * group_size
    return not (
        (VARIANT != "q4" and k in STOCK_QUAD_K)
        or not qmv_fast_layout(k, n, bits)
        or n % (2 * rps)
        or scales.shape != (n, k // group_size)
        or weight.shape[1] * 32 != k * bits
    )


def one_row_qmv(weight, scales, biases, bits, group_size, mode, dtype, rps):
    """A ``OneRowQmv`` on a ``_qmv_fast_layout``, else None."""
    if not _qmv_fast_layout(weight, scales, biases, bits, group_size, mode, dtype, rps):
        return None
    return OneRowQmv(weight, scales, biases, bits, group_size, dtype, rps)


def _init_rows_qmv(self: Any, weight, scales, biases, bits, group_size, dtype, geometry, unrolled):
    self._kernel = _kernel(bits, group_size, True, False)
    self._weights = (weight, scales, biases)
    self._k = int(scales.shape[-1]) * group_size
    self._n = int(weight.shape[0])
    self._dtype = dtype
    self._geometry = geometry
    self._launch = {}
    self._bits = bits
    self._group_size = group_size
    self._unrolled = unrolled


class RowsQmv:
    """``OneRowQmv`` for a block of rows: every row of ``x`` gets one-row
    ``qmv_fast`` bits. ``geometry(rows)`` gives the output columns per
    simdgroup and the rows each threadgroup applies its decoded weight tile
    to (a divisor of ``rows``); launch parameters are kept per row count.
    ``unrolled`` runs the fully unrolled tile (same bits) on tiles inside
    ``unrolled_tile_ok`` that this GPU computes bit-exactly (checked once per
    tile shape), else the rolled tile."""

    __slots__ = ("_kernel", "_weights", "_k", "_n", "_dtype", "_geometry", "_launch", "_bits", "_group_size", "_unrolled")

    # slot types (the slots are set by ``_init_rows_qmv``)
    _kernel: Any
    _weights: tuple
    _k: int
    _n: int
    _dtype: Any
    _geometry: Any
    _launch: dict
    _bits: int
    _group_size: int
    _unrolled: bool

    if VARIANT == "q4":

        def __init__(self, weight, scales, biases, bits, group_size, dtype, geometry, unrolled=False):
            _init_rows_qmv(self, weight, scales, biases, bits, group_size, dtype, geometry, unrolled)

    else:

        def __init__(self, weight, scales, biases, bits, group_size, dtype, geometry):  # type: ignore[misc]  # variant signature
            _init_rows_qmv(self, weight, scales, biases, bits, group_size, dtype, geometry, False)

    def __call__(self, x: mx.array) -> mx.array:
        """``x`` is ``[..., K]`` of the planned dtype, row-contiguous."""
        rows = x.size // self._k
        launch = self._launch.get(rows)
        if launch is None:
            rps, per_group = self._geometry(rows)
            if (
                rows % per_group
                or self._n % (2 * rps)
                or (self._unrolled and not unrolled_tile_ok(self._bits, rps, per_group))
            ):
                raise ValueError(f"no {rps}x{per_group} tile for {rows} rows of {self._n}")
            template = [
                ("T", self._dtype),
                ("K_SIZE", self._k),
                ("N_SIZE", self._n),
                ("ROWS", per_group),
                ("RPS", rps),
            ]
            grid = (32, 2 * (rows // per_group), self._n // (2 * rps))
            kernel = self._kernel
            if self._unrolled:
                unrolled = _kernel(self._bits, self._group_size, True, True)
                shape = ("rows", self._bits, self._group_size, self._k, self._n, rows, per_group, rps, self._dtype)

                def run(probe):
                    return unrolled(
                        inputs=[probe, *self._weights],
                        template=template,
                        grid=grid,
                        threadgroup=(32, 2, 1),
                        output_shapes=[(rows, self._n)],
                        output_dtypes=[self._dtype],
                    )

                if unrolled_tile_verified(
                    shape, run, [self._weights], self._bits, self._group_size, rows, self._k, self._dtype
                ):
                    kernel = unrolled
            launch = self._launch[rows] = (kernel, template, grid)
        kernel, template, grid = launch
        return cast(mx.array, kernel(
            inputs=[x, *self._weights],
            template=template,
            grid=grid,
            threadgroup=(32, 2, 1),
            output_shapes=[(*x.shape[:-1], self._n)],
            output_dtypes=[self._dtype],
        )[0])


def _rows_qmv(weight, scales, biases, bits, group_size, mode, dtype, geometry, unrolled):
    if not _qmv_fast_layout(weight, scales, biases, bits, group_size, mode, dtype, 1):
        return None
    if unrolled:
        return RowsQmv(weight, scales, biases, bits, group_size, dtype, geometry, True)
    return RowsQmv(weight, scales, biases, bits, group_size, dtype, geometry)


if VARIANT == "q4":

    def rows_qmv(weight, scales, biases, bits, group_size, mode, dtype, geometry, unrolled=False):
        """A ``RowsQmv`` on a ``_qmv_fast_layout`` (checked at one column per
    simdgroup; ``__call__`` checks the tile ``geometry`` picks), else None."""
        return _rows_qmv(weight, scales, biases, bits, group_size, mode, dtype, geometry, unrolled)

else:

    def rows_qmv(weight, scales, biases, bits, group_size, mode, dtype, geometry):  # type: ignore[misc]  # variant signature
        """A ``RowsQmv`` on a ``_qmv_fast_layout`` (checked at one column per
    simdgroup; ``__call__`` checks the tile ``geometry`` picks), else None."""
        return _rows_qmv(weight, scales, biases, bits, group_size, mode, dtype, geometry, False)


__all__ = [
    "MAX_ROWS",
    "OneRowQmv",
    "RowsQmv",
    "one_row_qmv",
    "quantized_linear",
    "quantized_linears",
    "quantized_linears_tiled",
    "rows_qmv",
    "unrolled_tile_ok",
]
