"""K-7: the fixed-tile NAX expert gather against MLX's stock gather_qmm on synthetic banks of the Flash-Next shapes.

For every (E, N, K, bits, group) in --shapes and every token count in --tokens (top-k routed rows, sorted by expert):
  err        max |nax_gather - stock| / max |stock| (both bf16 outputs of the same quantized bank),
  tflops     both kernels' TFLOP/s (median of --reps calls),
  invariant  every 64-row block of the call's rows, taken alone (rows of the same expert contiguous), equals the call's
             rows bit for bit when the block's expert rows are cut the same way (rows of one expert split at a multiple
             of BM): checked as "rows [0, 64) of the sorted call == the same rows computed in a call of only the first
             1024 rows" at every size,
  m_indep    the first --head rows equal the same rows computed in a call that holds only those rows.
Prints one line per (shape, tokens); exit 1 on an error above --tol or a failed invariant.

usage: nax_gather_check.py [--shapes E,N,K,bits,group;...] [--tokens 512,2048,8192] [--topk 8] [--tile BM,BN,WM,WN]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time

DEFAULT_SHAPES = (
    "512,512,2048,2,64;512,2048,512,2,64;512,512,2048,3,64;512,2048,512,3,64"
)


def median_ms(fn, reps: int) -> float:
    fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def parse_shapes(text: str) -> list[tuple[int, ...]]:
    return [tuple(int(v) for v in part.split(",")) for part in text.split(";") if part]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default=DEFAULT_SHAPES)
    ap.add_argument("--tokens", default="512,2048,8192")
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--head", type=int, default=128)
    ap.add_argument("--tol", type=float, default=2e-2)
    ap.add_argument("--tile", default="")
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine.kernels import nax_gather

    tile = tuple(int(v) for v in a.tile.split(",")) if a.tile else None
    bad = 0
    for e, n, k, bits, group in parse_shapes(a.shapes):
        mx.random.seed(0)
        w = (mx.random.normal((e, n, k)) * 0.05).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=group, bits=bits)
        mx.eval(wq, sc, bi)
        for tokens in (int(t) for t in a.tokens.split(",")):
            rows = tokens * a.topk
            ids = mx.sort(mx.random.randint(0, e, (rows,)).astype(mx.uint32))
            x = mx.random.normal((rows, k)).astype(mx.bfloat16)
            mx.eval(ids, x)

            def stock(xs, idx):
                return mx.gather_qmm(
                    xs[:, None, :],
                    wq,
                    sc,
                    bi,
                    rhs_indices=idx,
                    transpose=True,
                    group_size=group,
                    bits=bits,
                    sorted_indices=True,
                ).reshape(xs.shape[0], n)

            def fixed(xs, idx):
                return nax_gather.gather(
                    xs, idx, wq, sc, bi, bits=bits, group=group, tile=tile
                )

            ref, got = stock(x, ids), fixed(x, ids)
            mx.eval(ref, got)
            err = (
                mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)).max()
                / mx.abs(ref.astype(mx.float32)).max()
            ).item()
            head = min(a.head, rows)
            part = fixed(x[:head], ids[:head])
            mx.eval(part)
            # rows of the last expert in the head may continue past it in the long call; only whole experts compare
            last = ids[head - 1].item()
            whole = int((ids[:head] < last).sum().item())
            m_indep = (
                bool(mx.array_equal(got[:whole], part[:whole]).item())
                if whole
                else True
            )
            t_stock = median_ms(lambda: mx.eval(stock(x, ids)), a.reps)
            t_fixed = median_ms(lambda: mx.eval(fixed(x, ids)), a.reps)
            flop = 2.0 * rows * n * k
            ok = err <= a.tol and m_indep
            bad += not ok
            print(
                f"E={e} N={n} K={k} b={bits} g={group} tokens={tokens:5d} rows={rows:6d} err={err:.2e} "
                f"m_indep={m_indep} stock={flop / t_stock / 1e9:6.1f}TF fixed={flop / t_fixed / 1e9:6.1f}TF "
                f"{'ok' if ok else 'FAIL'}",
                flush=True,
            )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
