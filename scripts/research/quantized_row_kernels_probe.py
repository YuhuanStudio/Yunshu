"""N-4 probe: the three few-row quantized matmuls (row_exact_qmv, sg8 invariant, lane_qmm) per contract.

For each projection shape and row count it records, per implementation: whether every row equals the stock
one-row ``quantized_matmul`` bit for bit, whether the implementation equals each other one, and the time per call.
Run through gpuq: ``gpuq submit --label n4-qmv-probe -- python scripts/research/quantized_row_kernels_probe.py OUT.json``.
Exit nonzero when no implementation produced a result (fails closed).
"""

from __future__ import annotations

import json
import sys
import time

IMPLS = ("stock_rows", "row_exact", "sg8", "lane")
# (name, K, N, bits, group): Qwen3.8-27B and Flash-Next projection shapes
SHAPES = [
    ("27b_gateup", 5120, 17408, 4, 64),
    ("27b_down", 17408, 5120, 4, 64),
    ("27b_qkv", 5120, 8192, 4, 64),
    ("27b_o", 6144, 5120, 4, 64),
    ("fn_hidden", 2048, 2048, 4, 64),
    ("fn_narrow", 2048, 64, 4, 64),
    ("27b_gateup_b8", 5120, 17408, 8, 64),
]
ROWS = (1, 2, 4, 7, 8, 16)


def compare_table(outputs: dict, stock_rows: list) -> dict:
    """``outputs`` impl -> list of row arrays (or None); returns per-impl equality to the stock rows and to each other."""
    eq_stock, eq_pair = {}, {}
    for name, rows in outputs.items():
        eq_stock[name] = (
            None
            if rows is None
            else all(a == b for a, b in zip(rows, stock_rows, strict=True))
        )
    names = [n for n, r in outputs.items() if r is not None]
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            eq_pair[f"{a}={b}"] = all(
                x == y for x, y in zip(outputs[a], outputs[b], strict=True)
            )
    return {"equals_stock_one_row": eq_stock, "pairwise": eq_pair}


def median_ms(fn, repeat: int = 7, chain: int = 16) -> float:
    import mlx.core as mx

    times = []
    for _ in range(repeat + 1):
        t0 = time.perf_counter()
        mx.eval([fn() for _ in range(chain)])
        times.append((time.perf_counter() - t0) / chain * 1e3)
    times = sorted(times[1:])
    return times[len(times) // 2]


def run(out_path: str) -> int:
    import mlx.core as mx
    import mlx.nn as nn

    from yunshu_engine.blocks.linear import LaneLinear, eligible
    from yunshu_engine.kernels import select
    from yunshu_engine.kernels.omlx import row_exact_qmv
    from yunshu_engine.kernels.omlx import verify_qmm as qmm

    results = []
    for name, k, n, bits, group in SHAPES:
        mx.random.seed(1)
        lin = nn.QuantizedLinear(k, n, bias=False, group_size=group, bits=bits)
        lin.weight = mx.random.randint(0, 2**31 - 1, lin.weight.shape).astype(mx.uint32)
        lin.scales = lin.scales.astype(mx.bfloat16)  # production dtypes
        lin.biases = lin.biases.astype(mx.bfloat16)
        mx.eval(lin.parameters())
        lane = LaneLinear.from_quantized(lin) if eligible(lin) else None
        for rows in ROWS:
            x = (mx.random.normal((rows, k)) * 0.5).astype(mx.bfloat16)
            mx.eval(x)

            def make(xx):
                nrows = int(xx.shape[0])

                def stock():
                    return mx.concatenate([lin(xx[r : r + 1]) for r in range(nrows)])

                def sg8():
                    if nrows > 8 or not select.accepts(
                        "verify.qmm",
                        "sg8",
                        (max(nrows, 4), k, n),
                        xx.dtype,
                        (bits, group),
                    ):
                        return None
                    x2 = (
                        xx
                        if nrows >= 4
                        else mx.concatenate(
                            [xx, mx.zeros((4 - nrows, k), dtype=xx.dtype)]
                        )
                    )
                    return qmm.vk_qmm_sg8(
                        x2,
                        lin.weight,
                        lin.scales,
                        lin.biases,
                        group_size=group,
                        bits=bits,
                    )[:nrows]

                return {
                    "stock_rows": stock,
                    "row_exact": lambda: row_exact_qmv.quantized_linear(lin, xx),
                    "sg8": sg8,
                    "lane": (lambda: lane(xx)) if lane is not None else (lambda: None),
                }

            fns = make(x)
            solo = make(x[:1])
            outs, times, invariant = {}, {}, {}
            for impl, fn in fns.items():
                try:
                    y = fn()
                except (
                    Exception
                ) as exc:  # a kernel refusing a shape is a result, not a crash
                    outs[impl], times[impl] = (
                        None,
                        f"error: {type(exc).__name__}: {exc}"[:120],
                    )
                    continue
                if y is None:
                    outs[impl], times[impl] = None, None
                    continue
                mx.eval(y)
                outs[impl] = [y[r].tolist() for r in range(rows)]
                y1 = solo[impl]()
                mx.eval(y1)
                invariant[impl] = (
                    y1[0].tolist() == outs[impl][0]
                )  # row 0 alone == row 0 inside the batch
                times[impl] = round(median_ms(fn), 4)
            table = compare_table(outs, outs["stock_rows"])
            results.append(
                {
                    "shape": name,
                    "K": k,
                    "N": n,
                    "bits": bits,
                    "group": group,
                    "rows": rows,
                    "ms": times,
                    "row_invariant_vs_solo": invariant,
                    **table,
                }
            )
            print(json.dumps(results[-1]), flush=True)
    with open(out_path, "w") as f:
        json.dump(results, f, indent=1)
    produced = sum(1 for r in results for v in r["ms"].values() if isinstance(v, float))
    return 0 if produced else 1


if __name__ == "__main__":
    sys.exit(run(sys.argv[1].removeprefix("--out=")))
