"""Research: time the tiled lane kernel at several split-K counts per projection shape (rows 1 and 6, weights streamed cold).

    python scripts/research/lane_splitk.py [--shapes 9b|27b] [--sks 1 2 4 8]    (gpuq only; JSON per shape)

split_k() picks 1-8 K slices from the tile count and K; a different count changes the slice-order sum, so a better one is a
cross-version change of the shape's bits (identity within a version holds because every path uses the same count).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lane_prefetch import SHAPES, median_ms  # noqa: E402


def best(table: dict[int, float]) -> int:
    """Count with the lowest time."""
    return min(table, key=table.__getitem__)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", choices=sorted(SHAPES), default="9b")
    ap.add_argument("--sks", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 6])
    ap.add_argument("--reps", type=int, default=9)
    a = ap.parse_args()
    import mlx.core as mx

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from yunshu_engine.kernels.tensorfold import lane_qmm

    mx.random.seed(0)
    for name, (k, n, copies) in SHAPES[a.shapes].items():
        w = mx.random.normal((n, k)).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
        wt = lane_qmm.tile_weight(wq, 32, 64, bits=4)
        sbt = lane_qmm.pack_scales(sc, bi)
        mx.eval(wt, sbt)
        ws = [(wt + 0, sbt + 0) for _ in range(copies)]
        mx.eval(ws)
        row: dict = {
            "shape": name,
            "K": k,
            "N": n,
            "default_sk": lane_qmm.split_k(n, k),
        }
        for m in a.rows:
            x = (mx.random.normal((m, k), key=mx.random.key(m)) * 0.5).astype(
                mx.bfloat16
            )
            mx.eval(x)
            t: dict[int, float] = {}
            for sk in a.sks:
                if sk * 8 > k // 64 * 8 or (k // 64) < sk:
                    continue
                t[sk] = round(
                    median_ms(
                        lambda sk=sk: [
                            lane_qmm.lane_matmul(x, p, q, tiled=True, sk=sk)
                            for p, q in ws
                        ],
                        a.reps,
                    )
                    * 1e3
                    / copies,
                    1,
                )
            row[f"M{m}_us"] = t
            row[f"M{m}_best"] = best(t)
        print(json.dumps(row), flush=True)
        ws = []
        mx.clear_cache()
    print(json.dumps({"complete": True}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
