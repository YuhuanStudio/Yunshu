"""How exact is each quantized matmul of a prompt on this GPU, and what does it cost? One process per setting: MLX reads it once.

    MLX_ENABLE_INT8_QMM=0|1 qmm_error.py        (unset: MLX's own default)

Against float32 arithmetic on weights dequantized with float32 scales. ``floor`` is the exact answer rounded to bf16: nothing that returns bf16 is
closer. Kernels: MLX's quantized matmul, our NAX lane (it starts at 512 rows; shorter prompts take its padded loader), MLX's expert gather, and MLX's
quantized matmul with float32 input and scales, whose result is rounded to bf16 at the end."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[2] / "python")]
os.environ.setdefault("MLX_ENABLE_TF32", "0")


def main() -> int:
    import mlx.core as mx

    from yunshu_engine.kernels import nax_prefill
    from yunshu_engine.kernels.tensorfold import lane_qmm

    print(
        "mlx",
        mx.__version__,
        "MLX_ENABLE_INT8_QMM",
        os.environ.get("MLX_ENABLE_INT8_QMM", "unset"),
        "lane",
        nax_prefill.enable(),
    )
    bf, fp = mx.bfloat16, mx.float32

    def timed(fn, x):
        """Milliseconds of one call: 16 calls on different inputs in one evaluation."""
        xs = [x + i for i in range(16)]
        mx.eval(xs)
        best = 1e9
        for _ in range(5):
            t = time.perf_counter()
            mx.eval([fn(v) for v in xs])
            best = min(best, time.perf_counter() - t)
        return best / 16 * 1e3

    for bits in (4, 6, 8):
        mx.random.seed(bits)
        w = (mx.random.normal((1024, 2048)) * 0.02).astype(bf)
        q, s, b = mx.quantize(w, group_size=64, bits=bits)
        s32, b32 = s.astype(fp), b.astype(fp)
        how = dict(group_size=64, bits=bits)
        dense = mx.dequantize(q, s32, b32, **how)
        tiled, pairs = (
            lane_qmm.tile_weight(q, lane_qmm.NT, 64, bits=bits),
            lane_qmm.pack_scales(s, b),
        )
        # eight experts of the same shape for the gather
        many = [
            mx.quantize((mx.random.normal((1024, 2048)) * 0.02).astype(bf), **how)
            for _ in range(8)
        ]
        eq, es, eb = (mx.stack(v) for v in zip(*many, strict=True))
        edense = mx.dequantize(eq, es.astype(fp), eb.astype(fp), **how)
        for rows in (8, 31, 42, 170, 512, 1024, 2048):
            x = mx.random.normal((rows, 2048)).astype(bf)
            pick = mx.sort(mx.random.randint(0, 8, (rows,))).astype(mx.uint32)
            true = x.astype(fp) @ dense.T
            etrue = (x.astype(fp)[:, None] @ edense[pick].swapaxes(1, 2))[:, 0]
            kernels = {
                "mlx": (
                    lambda v: mx.quantized_matmul(v, q, s, b, transpose=True, **how),
                    true,
                ),
                "mlx fp32": (
                    lambda v: mx.quantized_matmul(
                        v.astype(fp), q, s32, b32, transpose=True, **how
                    ).astype(bf),
                    true,
                ),
                "gather": (
                    lambda v, p=pick: mx.gather_qmm(
                        v[:, None],
                        eq,
                        es,
                        eb,
                        rhs_indices=p,
                        transpose=True,
                        sorted_indices=True,
                        **how,
                    )[:, 0],
                    etrue,
                ),
                "gather fp32": (
                    lambda v, p=pick: mx.gather_qmm(
                        v[:, None].astype(fp),
                        eq,
                        es.astype(fp),
                        eb.astype(fp),
                        rhs_indices=p,
                        transpose=True,
                        sorted_indices=True,
                        **how,
                    )[:, 0].astype(bf),
                    etrue,
                ),
            }
            if rows % 512 == 0:
                kernels["lane"] = (
                    lambda v: nax_prefill.matmul(v, tiled, pairs, bits=bits),
                    true,
                )
            else:
                kernels["lane"] = (
                    lambda v: nax_prefill.split_matmul(v, tiled, pairs, bits=bits),
                    true,
                )
            floor = mx.abs(true.astype(bf) - true).mean().item()
            line, got = [f"{bits} bit {rows:5d} rows  floor {floor:.6f}"], {}
            for name, (fn, ref) in kernels.items():
                try:
                    got[name] = fn(x)
                    err = mx.abs(got[name].astype(fp) - ref).mean().item()
                    line.append(f"{name} {err:.6f} ({timed(fn, x):.3f} ms)")
                except Exception as exc:  # noqa: BLE001 - a kernel may refuse a shape: say so
                    line.append(f"{name} refused: {str(exc)[:60]}")
            if "lane" in got:
                line.append(
                    f"mlx == lane {mx.array_equal(got['mlx'], got['lane']).item()}"
                )
            print(" | ".join(line), flush=True)
    print("DONE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
