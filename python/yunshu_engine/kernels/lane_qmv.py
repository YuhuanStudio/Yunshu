# Upstream (inspired): ml-explore/mlx (MIT) mlx/backend/metal/kernels/quantized.h @ v0.32.3 (qmv: activations pre-scaled by 2^-4j, the nibble read as word & (0xF << 4j))
"""One-row 4-bit projection on the lane layout: a vector kernel where the lane matmul runs a 16-row tensor-op tile.

The lane layout (``tensorfold.lane_qmm.tile_weight`` / ``pack_scales``) stores a projection in 32-column tiles; a
tile's group is one contiguous ``32 columns x 8 words`` block and its scale / bias pair sits at ``[group][column]``.
Prefill and verify rows (M > 1) multiply through the tensor-op lane kernel, which keeps one arithmetic for every row
count; one decode row used 1/16 of its 16-row tile and ran 15-65% slower than MLX's own quantized matvec on the shapes of
Qwen3.5-35B-A3B (lane_shape_bench: 6.1 us against 3.5 us on a 512-wide projection, 14.4 against 9.9 on 4096 x 2048).
This kernel is the column-per-lane vector form of the same layout: lane ``l`` of a simdgroup owns column ``l`` of
the tile, reads that column's group as two 16-byte loads (the simdgroup reads one contiguous 1 KiB block per group), and
accumulates ``scale * sum(x_i q_i) + bias * sum(x_i)`` in float32. As in MLX's qmv the activations are pre-multiplied by
``2^-4j`` so the nibble ``q_j`` is read as ``word & (0xF << 4j)`` with no shifts; the products are exact in float32.
``SK`` simdgroups split the K groups of one tile and add their partial sums in slice order, so the bits are fixed by the
shape. Not bit-equal to the tensor-op lane kernel (another summation order): a quality-gate matter, not an identity one.

Idea and nibble trick: MLX ``mlx/backend/metal/kernels/quantized.h`` (qmv, MIT); the layout is the lane layout's.
"""

from __future__ import annotations

from typing import Any

import mlx.core as mx

NT = 32  # columns per tile (the lane layout's)
GS = 64  # group size

_SOURCE = r"""
  const ushort lane = thread_index_in_simdgroup;
  const ushort sg = simdgroup_index_in_threadgroup;
  const int tile = threadgroup_position_in_grid.x;
  constexpr int KG = K / 64;
  const int g_begin = (int(sg) * KG) / SK;
  const int g_end = ((int(sg) + 1) * KG) / SK;

  threadgroup float4 xp4[SK][2][16];
  threadgroup float* xps = (threadgroup float*)&xp4[sg][0][0];
  threadgroup float part[SK > 1 ? SK - 1 : 1][32];

  // 2^-(4j) for this lane's x positions (i % 8 == lane % 8)
  const float f = 1.0f / float(1u << (4u * (uint(lane) & 7u)));
  const device uint4* wq = (const device uint4*)Wq;
  const device uint* sbw = (const device uint*)SBt;
  const int col = tile * 32 + int(lane);

  float acc = 0.0f;
  int buf = 0;
  for (int g = g_begin; g < g_end; g++) {
    const float x0 = float(X[g * 64 + lane]);
    const float x1 = float(X[g * 64 + 32 + lane]);
    xps[buf * 64 + lane] = x0 * f;
    xps[buf * 64 + 32 + lane] = x1 * f;
    const float xsum = simd_sum(x0 + x1);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const int wi = ((tile * KG + g) * 32 + int(lane)) * 2;
    const uint4 a = wq[wi];
    const uint4 b = wq[wi + 1];
    const uint w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float s = 0.0f;
    for (int i = 0; i < 8; i++) {
      const float4 x_lo = xp4[sg][buf][i * 2];
      const float4 x_hi = xp4[sg][buf][i * 2 + 1];
      const uint u = w[i];
      s += x_lo.x * float(u & 0x0000000Fu);
      s += x_lo.y * float(u & 0x000000F0u);
      s += x_lo.z * float(u & 0x00000F00u);
      s += x_lo.w * float(u & 0x0000F000u);
      s += x_hi.x * float(u & 0x000F0000u);
      s += x_hi.y * float(u & 0x00F00000u);
      s += x_hi.z * float(u & 0x0F000000u);
      s += x_hi.w * float(u & 0xF0000000u);
    }
    const vec<bfloat, 2> sb = as_type<vec<bfloat, 2>>(sbw[g * N + col]);
    acc = fma(float(sb[0]), s, fma(float(sb[1]), xsum, acc));
    buf ^= 1;
  }
  if (SK > 1) {
    if (sg > 0) part[sg - 1][lane] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
      for (int s2 = 1; s2 < SK; s2++) acc += part[s2 - 1][lane];
      Y[col] = static_cast<bfloat>(acc);
    }
  } else {
    Y[col] = static_cast<bfloat>(acc);
  }
"""

_compiled: dict[tuple, Any] = {}


def split_k(n: int, k: int) -> int:
    """K slices of one tile: 8 (one simdgroup per slice), fewer when K has fewer groups. Measured per shape against the stock
    matvec and the lane kernel (lane_shape_bench, Qwen3.5-35B-A3B and Qwen3.8-27B projections): 8 slices is the best or within
    2 % of the best on every shape from 512 x 2048 to 17408 x 5120; fewer slices run 20-60 % slower on long K."""
    return min(8, k // GS)


def supports(n: int, k: int, bits: int, group: int, tiled: bool) -> bool:
    return (
        bits == 4
        and group == GS
        and tiled
        and n % NT == 0
        and k % GS == 0
        and k >= 4 * GS
    )


def qmv_one(
    x: mx.array, weight: mx.array, sbt: mx.array, n: int, k: int, sk: int | None = None
) -> mx.array:
    """``x`` (..., k) bf16 with one row, times the lane-layout 4-bit projection: (..., n) bf16."""
    sk = split_k(n, k) if sk is None else int(sk)
    key = (n, k, sk)
    run: Any = _compiled.get(key)
    if run is None:
        consts = "".join(
            f"  constexpr int {c} = {v};\n" for c, v in (("N", n), ("K", k), ("SK", sk))
        )
        run = _compiled[key] = mx.fast.metal_kernel(
            name=f"yunshu_lane_qmv_{n}_{k}_{sk}",
            input_names=["X", "Wq", "SBt"],
            output_names=["Y"],
            source=consts + _SOURCE,
        )
    y: mx.array = run(
        inputs=[x.reshape(1, k), weight, sbt],
        grid=(n // NT * 32 * sk, 1, 1),
        threadgroup=(32 * sk, 1, 1),
        output_shapes=[(1, n)],
        output_dtypes=[mx.bfloat16],
    )[0]
    return y.reshape(*x.shape[:-1], n)
