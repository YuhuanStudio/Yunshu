"""K-5: which fixed tile (BM, BN, WM, WN) is fastest per weak shape, at M = 512 / 2048 / 8192.

The tile of a shape never depends on M (so a row's bits never depend on the call's row count), but it may depend on the
shape. For each shape in --shapes (N,K,bits,group triples separated by ';') and each candidate tile, prints the median
TFLOP/s per M next to MLX's stock quantized matmul, and the tile's flags: "!" a 64-row block inside the M-row call differs from the block
alone (not invariant), "X" the output is wrong against stock (relative error above 2e-2).

usage: nax_raw_sweep.py [--shapes '320,10240,8,64;640,2560,8,128'] [--rows 512,2048,8192] [--reps 5]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

# a tile whose output differs from stock by more than this (relative to the largest value) is wrong, marked X
CORRECT = 2e-2
DEFAULT_SHAPES = "320,10240,8,64;640,2560,8,128;2560,6144,5,128;10240,2560,8,64;512,2560,8,64;48,2560,8,64"
TILES = [
    (64, 64, 2, 2),
    (64, 128, 2, 2),
    (128, 64, 2, 2),
    (128, 128, 2, 2),
    (64, 32, 2, 2),
    (32, 64, 2, 2),
    (64, 64, 4, 1),
    (128, 64, 4, 1),
    (64, 64, 1, 4),
]


def parse_shapes(text: str) -> list[tuple[int, int, int, int]]:
    out = []
    for item in text.split(";"):
        n, k, bits, group = (int(v) for v in item.split(","))
        out.append((n, k, bits, group))
    return out


def tile_ok(tile: tuple[int, int, int, int]) -> bool:
    """A tile the kernel's fragments allow: 16-row / 16-column fragments per simdgroup."""
    bm, bn, wm, wn = tile
    return bm % (16 * wm) == 0 and bn % (16 * wn) == 0


def median_ms(fn, reps: int) -> float:
    fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=DEFAULT_SHAPES)
    ap.add_argument("--rows", default="512,2048,8192")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    import mlx.core as mx
    import numpy as np

    from yunshu_engine.kernels import nax_prefill, nax_raw

    print(f"nax_prefill.enable(): {nax_prefill.enable()}", flush=True)
    rng = np.random.default_rng(2)
    for n, k, bits, group in parse_shapes(a.shapes):
        w = mx.array(rng.integers(0, 2**32, size=(n, k * bits // 32), dtype=np.uint32))
        s = mx.array(
            (rng.standard_normal((n, k // group)) * 0.02).astype("float32")
        ).astype(mx.bfloat16)
        b = mx.array(
            (rng.standard_normal((n, k // group)) * 0.02).astype("float32")
        ).astype(mx.bfloat16)
        mx.eval(w, s, b)
        for m in [int(r) for r in a.rows.split(",")]:
            x = mx.array((rng.standard_normal((m, k)) * 0.5).astype("float32")).astype(
                mx.bfloat16
            )
            mx.eval(x)
            flops = 2.0 * m * n * k
            stock_ms = median_ms(
                lambda: mx.eval(
                    mx.quantized_matmul(
                        x, w, s, b, transpose=True, group_size=group, bits=bits
                    )
                ),
                a.reps,
            )
            line = [
                f"N={n} K={k} {bits}b/g{group} M={m}: stock {flops / stock_ms / 1e9:6.1f}"
            ]
            for tile in TILES:
                if not tile_ok(tile):
                    continue
                try:
                    ms = median_ms(
                        lambda t=tile: mx.eval(
                            nax_raw.matmul(x, w, s, b, bits=bits, group=group, config=t)
                        ),
                        a.reps,
                    )
                    y = nax_raw.matmul(x, w, s, b, bits=bits, group=group, config=tile)
                    alone = nax_raw.matmul(
                        x[:64], w, s, b, bits=bits, group=group, config=tile
                    )
                    same = bool((y[:64] == alone).all().item())
                    ref = mx.quantized_matmul(
                        x, w, s, b, transpose=True, group_size=group, bits=bits
                    ).astype(mx.float32)
                    err = float(mx.abs(y.astype(mx.float32) - ref).max().item()) / max(
                        float(mx.abs(ref).max().item()), 1e-9
                    )
                    flag = ("" if same else "!") + ("" if err < CORRECT else "X")
                    line.append(f"{tile}:{flops / ms / 1e9:6.1f}{flag}")
                except Exception as exc:  # noqa: BLE001 - a tile the header cannot instantiate is skipped
                    line.append(f"{tile}:err({type(exc).__name__})")
            print("  ".join(line), flush=True)
    sys.exit(0)


if __name__ == "__main__":
    main()
