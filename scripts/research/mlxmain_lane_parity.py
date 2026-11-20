"""GPUQ-only: the lane NAX QMM (nax_prefill) must compile on the installed MLX and equal mx.quantized_matmul bitwise.

--dry-run validates arguments only (no MLX import). Exits nonzero on the first compile error or mismatch.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bits", type=int, nargs="+", default=[4, 5, 8])
    p.add_argument("--bm", type=int, nargs="+", default=[64, 128])
    p.add_argument(
        "--shape",
        type=int,
        nargs=3,
        default=[2048, 5120, 17408],
        metavar=("M", "K", "N"),
    )
    p.add_argument("--dry-run", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.dry_run:
        print(json.dumps(vars(a)))
        return 0
    import time

    import mlx.core as mx

    from yunshu_engine.kernels import nax_prefill
    from yunshu_engine.kernels.tensorfold import lane_qmm

    m, k, n = a.shape
    mx.random.seed(0)
    x = (mx.random.normal((m, k)) * 0.1).astype(mx.bfloat16)
    w = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
    bad = 0
    for bits in a.bits:
        q, s, b = mx.quantize(w, group_size=64, bits=bits)
        qt = lane_qmm.tile_weight(q, bits=bits)
        sbt = lane_qmm.pack_scales(s, b)
        ref = mx.quantized_matmul(x, q, s, b, transpose=True, group_size=64, bits=bits)
        mx.eval(qt, sbt, ref)

        def timed(fn):
            mx.eval(fn())
            t = time.perf_counter()
            mx.eval([fn() for _ in range(10)])
            return (time.perf_counter() - t) / 10 * 1e3

        stock_ms = timed(
            lambda: mx.quantized_matmul(
                x, q, s, b, transpose=True, group_size=64, bits=bits
            )
        )
        for bm in a.bm:
            run = nax_prefill.make(
                mx, x, qt, None, None, bits=bits, bm=bm, bn=64, sbt=sbt
            )
            out = run()
            mx.eval(out)
            eq = bool(mx.array_equal(out, ref).item())
            diff = float(
                mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32))).item()
            )
            print(
                json.dumps(
                    dict(
                        bits=bits,
                        bm=bm,
                        shape=[m, k, n],
                        bit_equal=eq,
                        max_abs=diff,
                        lane_ms=timed(run),
                        stock_ms=stock_ms,
                    )
                ),
                flush=True,
            )
            bad += not eq
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
