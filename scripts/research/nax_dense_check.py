"""P-2.1 NAX route: the fixed-tile NAX dense bf16 matmul against MLX's stock matmul on a checkpoint's real dense shapes.

For every distinct dense bf16 projection shape (N, K; read from the safetensors headers) and each candidate tile:
  equal   the tile's output at M rows == stock's full-chunk (2048-row) output rows [:M], bit for bit, for every M in --rows
  speed   median ms of the tile at M, of stock at M, and of the stock call padded to --floor rows (what split_stock does)
Prints one line per (shape, tile); exit 1 when some shape has no tile equal at every M. Needs NAX hardware (M5).

usage: nax_dense_check.py --model <checkpoint dir> [--rows 64,100,300,576,1024,1536,2048,4096] [--floor 1025]
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
import struct
import sys
import time
from collections import Counter

SKIP = ("embed", "lm_head", "ple", "mtp", "vision", "audio", "per_layer")
TILES = [
    (64, 128, 256, 2, 4),
    (64, 128, 128, 2, 4),
    (64, 64, 256, 2, 2),
    (128, 128, 256, 4, 4),
    (128, 64, 256, 2, 2),
    (64, 128, 512, 2, 4),
]


def shapes_of(headers: list[dict]) -> Counter:
    """Counter of (N, K) over the dense bf16 2-D ``layers.`` weights in safetensors headers."""
    counts: Counter = Counter()
    for header in headers:
        for name, meta in header.items():
            if name == "__metadata__" or not name.endswith(".weight"):
                continue
            if "layers." not in name or any(s in name for s in SKIP):
                continue
            if meta.get("dtype") != "BF16" or len(meta["shape"]) != 2:
                continue
            counts[(int(meta["shape"][0]), int(meta["shape"][1]))] += 1
    return counts


def read_headers(model_dir: str) -> list[dict]:
    out = []
    for path in sorted(glob.glob(f"{model_dir}/*.safetensors")):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            out.append(json.loads(fh.read(n)))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="64,100,300,576,1024,1536,2048,4096")
    ap.add_argument("--floor", type=int, default=1025)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--max-shapes", type=int, default=12)
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine.kernels import nax_dense

    rows = [int(r) for r in a.rows.split(",")]
    shapes = shapes_of(read_headers(a.model))
    if not shapes:
        print("no dense bf16 layer shapes found", file=sys.stderr)
        return 2
    print(f"{len(shapes)} distinct shapes: {dict(shapes)}", flush=True)

    def bench(fn):
        fn()
        ts = []
        for _ in range(a.reps):
            t = time.perf_counter()
            mx.eval(fn())
            ts.append((time.perf_counter() - t) * 1000)
        return statistics.median(ts)

    bad = 0
    for (n, k), _ in shapes.most_common(a.max_shapes):
        mx.random.seed(n * 7 + k)
        w = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
        x = (mx.random.normal((4096, k)) * 0.5).astype(mx.bfloat16)
        ref = mx.matmul(x[:2048], w.T)
        mx.eval(w, x, ref)
        good = None
        for tile in TILES:
            if not nax_dense.tile_ok(tile):
                continue
            equal = {}
            try:
                for m in rows:
                    mm = min(m, 2048)
                    y = nax_dense.matmul(x[:m], w, tile)
                    r = ref[:mm] if m <= 2048 else mx.matmul(x[:m], w.T)
                    equal[m] = bool(
                        mx.array_equal(y[:mm], r[:mm] if m > 2048 else r).item()
                    )
            except (
                Exception
            ) as exc:  # compile or launch failure: a finding, the tile is not usable
                print(
                    f"N={n} K={k} tile={tile} ERROR {type(exc).__name__}: {str(exc)[:300]}",
                    flush=True,
                )
                continue
            ok = all(equal.values())
            line = f"N={n} K={k} tile={tile} equal={ok} " + " ".join(
                f"{m}:{'=' if e else 'X'}" for m, e in equal.items()
            )
            if ok and good is None:
                good = tile
                for m in (300, 1024):
                    t_tile = bench(lambda: nax_dense.matmul(x[:m], w, tile))
                    t_stock = bench(lambda: mx.matmul(x[:m], w.T))
                    t_pad = bench(lambda: mx.matmul(x[: a.floor], w.T)[:m])
                    line += f" | M={m} tile {t_tile:.3f} ms stock {t_stock:.3f} pad{a.floor} {t_pad:.3f}"
            print(line, flush=True)
        if good is None:
            bad += 1
            print(f"N={n} K={k}: NO tile equal at every M", flush=True)
    print("complete: true" if not bad else f"FAIL: {bad} shapes without an equal tile")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
