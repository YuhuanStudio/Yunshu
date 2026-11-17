"""Which projection kernel for DenseBatch? One real quantized projection, three ways, at 1 / 4 / 8 rows.

  stock    the layer's own call (MLX quantized_matmul: qmv at one row, qmm above)
  rowexact kernels.omlx.row_exact_qmv.quantized_linear (row r == the one-row stock call, bit for bit)
  lane     kernels.lane_linear.LaneLinear (row-invariant lane matmul; one weight read at any row count)

Per call: ``us`` (100 independent calls evaluated once, the GPU-bound throughput: eval-per-call overstates small
kernels), whether row 0 of the M-row call equals the M=1 call of the same kernel (row invariance) and whether it equals
the stock M=1 call (bit-equal to the text fast path).

  dense_linear_bench.py --model DIR --out F.jsonl [--layer 0]
"""

from __future__ import annotations

import argparse
import json
import sys
import time

ROWS = (1, 4, 8)
CALLS = 100


def time_calls(fn, x, calls=CALLS):
    """Microseconds per call of ``fn(x)``: ``calls`` independent calls, one evaluation."""
    import mlx.core as mx

    mx.eval(fn(x))  # compile / warm
    t0 = time.perf_counter()
    outs = [fn(x) for _ in range(calls)]
    mx.eval(outs)
    return 1e6 * (time.perf_counter() - t0) / calls


def bits_equal(a, b):
    import mlx.core as mx

    return bool(mx.array_equal(a, b).item())


def compare(kernels, x_full, rows=ROWS, timer=time_calls):
    """``kernels``: name -> callable on x [rows, K]. Rows of ``x_full`` [max(rows), K] are the inputs.

    Returns one dict per (kernel, rows): us, invariant (row 0 of the M-row call == the same kernel's M=1 call),
    stock_bits (row 0 == the 'stock' kernel's M=1 call)."""
    import mlx.core as mx

    out = []
    one = {name: fn(x_full[:1]) for name, fn in kernels.items()}
    mx.eval(list(one.values()))
    for name, fn in kernels.items():
        for m in rows:
            x = x_full[:m]
            y = fn(x)
            mx.eval(y)
            out.append(
                dict(
                    kernel=name,
                    rows=m,
                    us=round(timer(fn, x), 2),
                    invariant=bits_equal(y[:1], one[name]),
                    stock_bits=bits_equal(y[:1], one["stock"]),
                )
            )
    return out


def projections(model, layer):
    """(name, QuantizedLinear) of one decoder layer: q, gate and down (the three shapes that matter)."""
    block = model.model.layers[layer]
    return [
        ("q_proj", block.self_attn.q_proj),
        ("gate_proj", block.mlp.gate_proj),
        ("down_proj", block.mlp.down_proj),
    ]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--layer", type=int, default=0)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from pathlib import Path

    import mlx.core as mx
    from mlx_lm.utils import load_model

    from yunshu_engine.arch.qwen35.kernels.omlx.row_exact_qmv import quantized_linear
    from yunshu_engine.blocks import linear as lane_linear

    model, _config = load_model(Path(a.model), lazy=False)
    with open(a.out, "x") as fh:
        for name, lin in projections(model, a.layer):
            k = int(lin.scales.shape[-1]) * int(lin.group_size)
            dtype = lin.scales.dtype
            mx.random.seed(0)
            x_full = mx.random.normal((max(ROWS), k)).astype(dtype)
            kernels = {
                "stock": lambda x, lin=lin: lin(x),
                "rowexact": lambda x, lin=lin: quantized_linear(lin, x),
            }
            if lane_linear.eligible(lin):
                lane = lane_linear.LaneLinear.from_quantized(lin)
                kernels["lane"] = lambda x, lane=lane: lane(x)
            for row in compare(kernels, x_full):
                row.update(proj=name, k=k, n=int(lin.scales.shape[0]), dtype=str(dtype))
                fh.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
        fh.write(json.dumps(dict(complete=True)) + "\n")
    sys.exit(0)


if __name__ == "__main__":
    main()
