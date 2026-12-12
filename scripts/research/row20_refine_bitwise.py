#!/usr/bin/env python3
"""SPEC-20 go/no-go: can a refine-style MPP matmul2d reproduce the score kernel's fp32 values bitwise?

SPEC-20's stop condition: "The refine must reproduce the score kernel's exact fp32 value per block.
If it cannot (an MPP tile's summation order), say so and stop." Probe v2 stage B verified the dot
product is bitwise-equal across N in {32,40,64} and M in {64,128} at D=128; M=4 (one row x 4 heads,
the per-row refine shape) is untested. This measures it on production-shaped 3-D keys:

  1. the production score kernel (qzs._kernel("score", 512)) -> S [rows, blocks] fp32
  2. a refine-style kernel: per threadgroup R rows, 32-block key tiles staged in threadgroup memory,
     MPP matmul2d (M = R*4 heads, N = 32, D = 128, the score kernel's descriptor flags), then the
     exact zen_store_scores arithmetic (head-order relu-sum as a float4 view, /= inv, -0.0
     normalization) -> OUT [rows, blocks] fp32
  3. bitwise comparison of OUT vs S for R=1 (M=4) and R=4 (M=16).

If either is bitwise-equal, the refine kernel is free to use that M/N tiling. If neither is, the
spec says stop and hand the summation-order question to the lead.

    gpuq submit --label s20-e1 --mem-gb 4 --priority 0 --quiet \
        --out results/row20-e1.json -- \
        python scripts/research/row20_refine_bitwise.py --out results/row20-e1.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

ROWS, BLOCKS = 64, 8192

_REFINE_HEADER = """
#include <metal_simdgroup>
#include <metal_stdlib>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;

#define DIM 128u
#define HEADS 4u
#define NTILE 32u
#define RROWS @R@
#define MV @M@
#define GROUPS (NTILE / 4u)

struct MiniRefineTile {
  alignas(16) bfloat k[NTILE * DIM];
  alignas(16) float products[MV * NTILE];
};
"""

_REFINE_BODY = """
  const uint tid = thread_position_in_threadgroup.x;
  const uint row0 = threadgroup_position_in_grid.x * RROWS;
  const int BLOCKS = int(K_shape[1]);
  const float inv = DIV[0];
  device bfloat* Qm = const_cast<device bfloat*>(Q) + long(row0) * (HEADS * DIM);

  threadgroup MiniRefineTile tile;
  for (int t0 = 0; t0 < BLOCKS; t0 += NTILE) {
    for (uint c = tid; c < NTILE * (DIM / 8u); c += 256u) {
      const uint b = uint(t0) + c / (DIM / 8u);
      uint4 data = uint4(0);
      if (b < uint(BLOCKS)) {
        data = reinterpret_cast<device const uint4*>(K + long(b) * DIM)[c % (DIM / 8u)];
      }
      reinterpret_cast<threadgroup uint4*>(tile.k)[c] = data;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    using namespace mpp::tensor_ops;
    constexpr ushort M = MV, N = NTILE, D = DIM;
    auto kt = tensor(tile.k, dextents<int, 2>{D, N}, array<int, 2>{1, D});
    auto pt = tensor(tile.products, dextents<int, 2>{N, M}, array<int, 2>{1, N});
    auto qt = tensor(Qm, dextents<int, 2>{D, M}, array<int, 2>{1, D});
    auto q0 = qt.template slice<D, M>(0, 0);
    auto k0 = kt.template slice<D, N>(0, 0);
    constexpr auto desc =
        matmul2d_descriptor(M, N, D, false, true, false, matmul2d_descriptor::mode::multiply);
    matmul2d<desc, execution_simdgroups<8>> matmul;
    auto dots = matmul.template get_destination_cooperative_tensor<decltype(q0), decltype(k0), float>();
    matmul.run(q0, k0, dots);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dots.store(pt.template slice<N, M>(0, 0));
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the exact zen_store_scores arithmetic: head-order relu-sum as a float4 view, divide, normalize
    threadgroup const float4* p4 = reinterpret_cast<threadgroup const float4*>(tile.products);
    for (uint idx = tid; idx < RROWS * GROUPS; idx += 256u) {
      const uint r = idx / GROUPS, g = idx % GROUPS;
      float4 acc = max(p4[(r * HEADS + 0u) * GROUPS + g], 0.0f) +
                   max(p4[(r * HEADS + 1u) * GROUPS + g], 0.0f) +
                   max(p4[(r * HEADS + 2u) * GROUPS + g], 0.0f) +
                   max(p4[(r * HEADS + 3u) * GROUPS + g], 0.0f);
      acc /= inv;
      if (acc.x == 0.0f) acc.x = 0.0f;
      if (acc.y == 0.0f) acc.y = 0.0f;
      if (acc.z == 0.0f) acc.z = 0.0f;
      if (acc.w == 0.0f) acc.w = 0.0f;
      device float* dst = OUT + long(row0 + r) * long(BLOCKS) + uint(t0) + g * 4u;
      *reinterpret_cast<device float4*>(dst) = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="results/row20-e1.json")
    parser.add_argument("--rows", type=int, default=ROWS)
    parser.add_argument("--blocks", type=int, default=BLOCKS)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from yunshu_engine.arch.qwen4.kernels import qsa_zen_select as qzs

    rows, blocks = args.rows, args.blocks
    if args.dry_run:
        assert rows % 4 == 0 and blocks % 32 == 0, (
            "rows must divide by 4 (R=4) and blocks by 32"
        )
        print(
            f"dry-run OK: shape {rows} x {blocks}; R=1 (M=4) and R=4 (M=16) refine configs"
        )
        return 0

    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(11)
    q4 = mx.array(rng.normal(size=(1, 4, rows, 128)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k3 = mx.array(rng.normal(size=(1, 1, blocks, 128)).astype(np.float32)).astype(
        mx.bfloat16
    )
    comp = mx.full((rows,), blocks, mx.int32)
    div = qzs._divisor(float(np.sqrt(128.0)))
    q2 = mx.contiguous(q4.transpose(0, 2, 1, 3)).reshape(rows, 512)
    keys = mx.contiguous(k3.reshape(1, blocks, 128))

    block_tiles = (blocks + qzs.SCORE_BLOCKS - 1) // qzs.SCORE_BLOCKS
    row_tiles = rows // qzs.PREFILL_ROWS
    steps = min(
        qzs.MAX_STEPS, max(1, -(-row_tiles * block_tiles // qzs.MIN_SCORE_GROUPS))
    )
    off = mx.array([0, rows, 0, steps, (blocks + 31) // 32], dtype=mx.int32)
    scores = qzs._kernel("score", 512)(
        inputs=[q2, keys, comp, div, off],
        grid=(
            -(-block_tiles // steps) * qzs.SCORE_THREADS,
            row_tiles * qzs.SCORE_THREADS,
            1,
        ),
        threadgroup=(qzs.SCORE_THREADS, 1, 1),
        output_shapes=[(rows, blocks)],
        output_dtypes=[mx.float32],
    )[0]
    mx.eval(scores)
    s_np = np.array(scores)

    results = {"rows": rows, "blocks": blocks, "configs": {}}
    # (rows per TG, M width): R1_M4 is expected to fail (MPP rejects M=4 -- recorded),
    # R4_M16 is the E1 winner, R1_M16 is the production refine shape: one row per TG,
    # the 4 head columns real and 12 dummy columns reading a zero-padded q (columns are
    # independent in matmul2d, so the real columns must be bitwise -- verified here).
    q2_pad = mx.concatenate([q2, mx.zeros((4, 512), dtype=q2.dtype)])
    for r_rows, m_width, padded in ((1, 4, False), (4, 16, False), (1, 16, True)):
        key = f"R{r_rows}_M{m_width}"
        header = _REFINE_HEADER.replace("@R@", str(r_rows)).replace("@M@", str(m_width))
        body = _REFINE_BODY
        q_in = q2_pad if padded else q2
        try:
            kernel = mx.fast.metal_kernel(
                name=f"refine_bitwise_r{r_rows}",
                input_names=["Q", "K", "DIV"],
                output_names=["OUT"],
                source=body,
                header=header,
            )
            out = kernel(
                inputs=[q_in, keys, div],
                grid=(
                    (rows // r_rows) * 256,
                    1,
                    1,
                ),  # grid is in THREADS: one 256-thread TG per R rows
                threadgroup=(256, 1, 1),
                output_shapes=[(rows, blocks)],
                output_dtypes=[mx.float32],
            )[0]
            mx.eval(out)
            o_np = np.array(out)
            equal = bool(np.array_equal(o_np, s_np))
            bits_a = o_np.view(np.uint32).astype(np.int64)
            bits_b = s_np.view(np.uint32).astype(np.int64)
            ulp = np.abs(bits_a - bits_b)
            n_mismatch = int((ulp > 0).sum())
            results["configs"][key] = {
                "ok": True,
                "bitwise_equal": equal,
                "n_mismatch": n_mismatch,
                "of": int(ulp.size),
                "max_ulp": int(ulp.max()),
            }
        except Exception as exc:
            results["configs"][key] = {"ok": False, "error": str(exc)[:400]}

    good = [k for k, v in results["configs"].items() if v.get("bitwise_equal")]
    results["verdict"] = (
        f"GO: bitwise-equal refine config(s): {good}"
        if good
        else "STOP per spec: no refine config reproduces the score kernel's values bitwise"
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
