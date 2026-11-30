"""Decode attention of R rows on Gemma-4 shapes: the per-row stock sdpa loop (what ``layer_rows`` does) against the existing ragged kernel.

The ragged kernel (``kernels/ragged_attention.py``, the packed Qwen3.5 / Flash-Next decode attention) splits every row's key loop into fixed
absolute-position chunks and merges the chunk partials in order, so a row's bits do not depend on the other rows. This script times it on the Gemma-4
attention shapes (E2B: 8 query heads over 1 KV head; E4B: over 2) and checks its row invariance:

  sliding  head_dim 256, the last 512 keys           (28 of E2B's 35 layers)
  global   head_dim 512, every key of the row        (7 of 35)

For each (shape, rows, key length) it times ``reps`` x one step's worth of layers (the layer mix above) for
  stock   R stock ``scaled_dot_product_attention`` calls over R separate buffers, concatenated
  ragged  one ``ragged_decode_attention`` launch over one slot buffer (impl auto: key_parallel at 256, per_head at 512)
and records whether a row's ragged output beside others equals the same row alone (bit identity; the stock loop has it by construction).
Exits nonzero when a variant fails or the invariance check is false. Run through gpuq only.

usage: ragged_gemma_bench.py --out F.json [--rows 1,4,8] [--reps 20]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time

# (name, query heads, KV heads, head_dim, layers per step, key lengths of the rows' windows)
SHAPES = {
    "e2b": {"H": 8, "HKV": 1, "sliding": (256, 28, 512), "global": (512, 7)},
    "e4b": {"H": 8, "HKV": 2, "sliding": (256, 35, 512), "global": (512, 7)},
}
GLOBAL_LENGTHS = (1024, 4096)


def cells(shapes: dict, rows: list[int]) -> list[dict]:
    """The cells to time: one per (model, layer kind, rows, key length), rows with lengths spread around the cell's length (ragged on purpose)."""
    out = []
    for model, s in shapes.items():
        for kind in ("sliding", "global"):
            d, layers, *window = s[kind]
            lengths = [window[0]] if window else list(GLOBAL_LENGTHS)
            for r in rows:
                for length in lengths:
                    # row i keeps a different length (a window row is always full): rows differ so the raggedness is exercised
                    per_row = [
                        length if window else max(64, length - 61 * i) for i in range(r)
                    ]
                    out.append(
                        {
                            "model": model,
                            "kind": kind,
                            "H": s["H"],
                            "HKV": s["HKV"],
                            "D": d,
                            "layers": layers,
                            "rows": r,
                            "lengths": per_row,
                        }
                    )
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default="1,4,8")
    ap.add_argument("--reps", type=int, default=20)
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine.kernels import ragged_attention as ra

    results, bad = [], []
    for cell in cells(SHAPES, [int(x) for x in a.rows.split(",")]):
        H, HKV, D, R, L = (
            cell["H"],
            cell["HKV"],
            cell["D"],
            cell["rows"],
            cell["lengths"],
        )
        cap = max(L) + 64
        mx.random.seed(1)
        q = mx.random.normal((R, H, 1, D)).astype(mx.bfloat16)
        ks = [mx.random.normal((1, HKV, n, D)).astype(mx.bfloat16) for n in L]
        vs = [mx.random.normal((1, HKV, n, D)).astype(mx.bfloat16) for n in L]
        kbuf = mx.zeros((R, HKV, cap, D), dtype=mx.bfloat16)
        vbuf = mx.zeros((R, HKV, cap, D), dtype=mx.bfloat16)
        for i, n in enumerate(L):
            kbuf[i, :, :n] = ks[i][0]
            vbuf[i, :, :n] = vs[i][0]
        lengths = mx.array(L, dtype=mx.int32)
        scale = D**-0.5
        mx.eval(q, kbuf, vbuf, lengths, *ks, *vs)

        def stock() -> mx.array:
            return mx.concatenate(
                [
                    mx.fast.scaled_dot_product_attention(
                        q[i : i + 1], ks[i], vs[i], scale=scale
                    )
                    for i in range(R)
                ],
                axis=0,
            )

        def ragged(r: int = R) -> mx.array:
            return ra.ragged_decode_attention(
                q[:r],
                kbuf[:r],
                vbuf[:r],
                lengths[:r],
                scale,
                max(L[:r]),
                row_lengths=L[:r],
            )

        row = dict(cell)
        for name, fn in (("stock", stock), ("ragged", ragged)):
            try:
                mx.eval(fn())
                times = []
                for _ in range(a.reps):
                    t0 = time.perf_counter()
                    outs = [fn() for _ in range(cell["layers"])]
                    mx.eval(*outs)
                    times.append(time.perf_counter() - t0)
                row[f"{name}_ms"] = 1e3 * statistics.median(times)
            except (
                Exception
            ) as exc:  # a shape the kernel refuses is a result, and fails the run
                row[f"{name}_error"] = f"{type(exc).__name__}: {exc}"[:200]
                bad.append((cell["model"], cell["kind"], R, name))
        if R > 1 and "ragged_error" not in row:
            both = ragged()
            alone = mx.concatenate(
                [ragged_one(ra, q, kbuf, vbuf, lengths, scale, L, i) for i in range(R)],
                axis=0,
            )
            row["ragged_row_invariant"] = bool(mx.array_equal(both, alone))
            if not row["ragged_row_invariant"]:
                bad.append((cell["model"], cell["kind"], R, "invariance"))
        results.append(row)
        print(json.dumps(row), flush=True)
    with open(a.out, "w") as f:
        json.dump({"results": results, "failures": bad}, f, indent=1)
    if bad or not results:
        print("FAILED:", bad, flush=True)
        return 1
    print("complete: true")
    return 0


def ragged_one(ra, q, kbuf, vbuf, lengths, scale, L, i):
    """Row ``i`` alone through the same kernel (its own slot, its own length)."""
    return ra.ragged_decode_attention(
        q[i : i + 1],
        kbuf[i : i + 1],
        vbuf[i : i + 1],
        lengths[i : i + 1],
        scale,
        L[i],
        row_lengths=[L[i]],
    )


if __name__ == "__main__":
    sys.exit(main())
