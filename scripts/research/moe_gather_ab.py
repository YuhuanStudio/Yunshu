"""One sparse-MoE block at R decode rows on synthetic quantized experts: the row-exact pair kernels against stock gather_qmm (GPU; submit through gpuq).

    python moe_gather_ab.py [--rows 1,2,4,8] [--layers 40] [--sets 6] [--out OUT.json]

Shapes of Qwen4-35B-A3B (256 experts, top-8, D 2048, I 512, 4-bit g64). Variants, each timed as ``layers`` calls chained
into one eval (``sets`` distinct weight sets, so the SLC does not hold the experts): ``pairs`` (blocks.mlp_experts, one
kernel pair per route), ``gather`` (unsorted gather_qmm, what upstream runs below 64 routes), ``sorted`` (routes sorted by
expert, sorted_indices=True, as upstream runs from 64 routes). Routes are ``distinct`` (independent per row) or ``same``
(every row picks the same experts: the oMLX bench's four identical prompts). Exits nonzero on a failed comparison.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

E, D, I, TOPK, BITS, GROUP = 256, 2048, 512, 8, 4, 64


def routes(rows: int, kind: str, seed: int = 0) -> list[list[int]]:
    """Expert ids per row: ``distinct`` independent top-k sets, ``same`` one set repeated."""
    import random

    rng = random.Random(seed)
    first = rng.sample(range(E), TOPK)
    if kind == "same":
        return [list(first) for _ in range(rows)]
    if kind != "distinct":
        raise ValueError(kind)
    return [rng.sample(range(E), TOPK) for _ in range(rows)]


def unique_experts(table: list[list[int]]) -> int:
    return len({e for row in table for e in row})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="1,2,4,8")
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--sets", type=int, default=6)
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--out")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    import mlx.core as mx

    from yunshu_engine.blocks import mlp_experts

    def qproj(n: int, k: int) -> SimpleNamespace:
        w = mx.random.normal((E, n, k)).astype(mx.bfloat16) * 0.05
        q, s, b = mx.quantize(w, group_size=GROUP, bits=BITS)
        mx.eval(q, s, b)
        return SimpleNamespace(
            weight=q, scales=s, biases=b, bits=BITS, group_size=GROUP
        )

    sets = [
        SimpleNamespace(
            gate_proj=qproj(I, D), up_proj=qproj(I, D), down_proj=qproj(D, I)
        )
        for _ in range(args.sets)
    ]

    def gq(x, p, idx, srt):
        return mx.gather_qmm(
            x,
            p.weight,
            p.scales,
            p.biases,
            rhs_indices=idx,
            transpose=True,
            group_size=GROUP,
            bits=BITS,
            sorted_indices=srt,
        )

    def stock(sw, x, inds):  # x [R, D], inds [R, K] -> [R, K, D]
        r = x.shape[0]
        xe = mx.expand_dims(x, (-2, -3))
        g = gq(xe, sw.gate_proj, inds, False)
        u = gq(xe, sw.up_proj, inds, False)
        a = (g * mx.sigmoid(g)) * u
        return gq(a, sw.down_proj, inds, False).squeeze(-2).reshape(r, TOPK, D)

    def sorted_(sw, x, inds):
        r = x.shape[0]
        flat = inds.reshape(-1)
        order = mx.argsort(flat)
        inv = mx.argsort(order)
        xs = mx.expand_dims(x, (-2, -3)).reshape(r, 1, 1, D)
        xs = xs.reshape(r, D)[order // TOPK].reshape(-1, 1, D)
        idx = flat[order]
        g = gq(xs, sw.gate_proj, idx, True)
        u = gq(xs, sw.up_proj, idx, True)
        a = (g * mx.sigmoid(g)) * u
        y = gq(a, sw.down_proj, idx, True).squeeze(-2)
        return y[inv].reshape(r, TOPK, D)

    def pairs(sw, x, inds):
        return mlp_experts.experts_call(sw, x, inds)

    variants = {"pairs": pairs, "gather": stock, "sorted": sorted_}
    res: dict = {}
    for rows in [int(v) for v in args.rows.split(",")]:
        for kind in ("distinct", "same"):
            table = routes(rows, kind)
            inds = mx.array(table, dtype=mx.uint32)
            x = (mx.random.normal((rows, D)) * 0.1).astype(mx.bfloat16)
            mx.eval(inds, x)
            outs = {}
            for name, fn in variants.items():
                outs[name] = fn(sets[0], x, inds)
                mx.eval(outs[name])

                def run():
                    ys = [fn(sets[i % len(sets)], x, inds) for i in range(args.layers)]
                    mx.eval(ys)

                run()
                ts = []
                for _ in range(args.iters):
                    t0 = time.perf_counter()
                    run()
                    ts.append(time.perf_counter() - t0)
                ts.sort()
                res[f"{name}/r{rows}/{kind}"] = ts[len(ts) // 2] * 1e3
            ref = outs["gather"].astype(mx.float32)
            for name in ("pairs", "sorted"):
                err = float(mx.max(mx.abs(outs[name].astype(mx.float32) - ref)).item())
                scale = float(mx.max(mx.abs(ref)).item())
                if err > 0.05 * max(scale, 1e-3):
                    print(f"FAIL: {name} r{rows} {kind} differs {err} of {scale}")
                    return 1
            print(
                f"rows {rows} {kind:8s} unique {unique_experts(table):3d} | "
                + " ".join(f"{n} {res[f'{n}/r{rows}/{kind}']:.2f}ms" for n in variants),
                flush=True,
            )
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
