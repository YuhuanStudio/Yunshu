"""R-1.3c: is MLX's routed-expert gather (gather_qmm) bit-equal when R decode rows share one call?

Decode runs one row per forward; lockstep rows could share one gather over R rows if each (row, expert) product keeps the
bits of the one-row call. The model's own SwitchGLU sorts the tokens by expert when ``indices.size >= 64`` and takes a tiled
kernel then (different arithmetic), so a shared call has to be the unsorted ``gather_qmm`` the one-row call uses. This builds
random quantized expert banks of the real layouts (glm-5.3 / deepseek-v4: hidden 4096, expert width 2048, 2-bit affine
group 64; ``--bits/--group/--mode`` override), then for rows 1..``--rows`` compares every row of one ``gather_qmm`` over all
rows with the same row computed alone, for the gate/up shape (K=hidden) and the down shape (K=expert width), top-k 6 and
8, with experts shared between rows. Exit 1 on any difference. Run through gpuq (Metal).

usage: moe_gather_rows_probe.py [--rows 16] [--experts 64] [--hidden 4096] [--inter 2048] [--bits 2] [--group 64]
"""

from __future__ import annotations

import argparse
import sys


def pick_experts(rows: int, k: int, experts: int, seed: int) -> list[list[int]]:
    """Top-k expert ids per row: distinct within a row, random across rows (so rows share experts)."""
    import random

    rng = random.Random(seed)
    return [rng.sample(range(experts), k) for _ in range(rows)]


def probe(args: argparse.Namespace) -> int:
    import mlx.core as mx

    bad = 0
    for name, n, kdim in (
        ("gate/up", args.inter, args.hidden),
        ("down", args.hidden, args.inter),
    ):
        mx.random.seed(n + kdim)
        w = (mx.random.normal((args.experts, n, kdim)) * 0.05).astype(mx.bfloat16)
        q, scales, biases = mx.quantize(
            w, group_size=args.group, bits=args.bits, mode=args.mode
        )[:3]
        mx.eval(q, scales, biases)
        del w
        for k in (6, 8):
            for rows in range(1, args.rows + 1):
                inds = mx.array(
                    pick_experts(rows, k, args.experts, rows * 13 + k), dtype=mx.uint32
                )
                # SwitchGLU layout: gate/up x [B, L, 1, 1, K]; down x [B, L, k, 1, K] (one activation per chosen expert)
                if name == "down":
                    x = (mx.random.normal((rows, 1, k, 1, kdim)) * 0.5).astype(
                        mx.bfloat16
                    )
                else:
                    x = (mx.random.normal((rows, 1, 1, 1, kdim)) * 0.5).astype(
                        mx.bfloat16
                    )
                inds3 = inds.reshape(rows, 1, k)

                def call(xx, ii):
                    return mx.gather_qmm(
                        xx,
                        q,
                        scales,
                        biases,
                        rhs_indices=ii,
                        transpose=True,
                        group_size=args.group,
                        bits=args.bits,
                        mode=args.mode,
                        sorted_indices=False,
                    )

                got = call(x, inds3)
                mx.eval(got)
                differing = 0
                for r in range(rows):
                    ref = call(x[r : r + 1], inds3[r : r + 1])
                    if not bool(mx.array_equal(got[r : r + 1], ref).item()):
                        differing += 1
                verdict = (
                    "equal"
                    if not differing
                    else f"DIFFERS in {differing} of {rows} rows"
                )
                bad += bool(differing)
                print(
                    f"{name:7s} N={n} K={kdim} bits={args.bits} g={args.group} top-k={k} rows={rows}: {verdict}",
                    flush=True,
                )
    print(f"moe_gather_rows_probe done: {bad} differing cells", flush=True)
    return 1 if bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=16)
    ap.add_argument("--experts", type=int, default=64)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--inter", type=int, default=2048)
    ap.add_argument("--bits", type=int, default=2)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--mode", default="affine")
    return probe(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
