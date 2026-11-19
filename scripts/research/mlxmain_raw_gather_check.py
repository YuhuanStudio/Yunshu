"""GPUQ-only: nax_raw / nax_gather (kept on the MODV2 branches) compile on the installed MLX and agree with stock.

Run with PYTHONPATH pointing at the checkout that holds the module (``--mode raw`` needs kernels/nax_raw.py,
``--mode gather`` needs kernels/nax_gather.py). Exit 1 on a compile error, a numeric mismatch with stock, or when a row's
bits depend on the call's row count. --dry-run validates arguments only.
"""

from __future__ import annotations

import argparse
import json
import sys


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("raw", "gather"), required=True)
    p.add_argument("--bits", type=int, nargs="+", default=[4, 8])
    p.add_argument("--dry-run", action="store_true")
    return p


def rel(a, b, mx) -> float:
    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    return float((mx.max(mx.abs(a - b)) / mx.max(mx.abs(b))).item())


def check_raw(bits: int) -> bool:
    import mlx.core as mx

    from yunshu_engine.kernels import nax_raw

    mx.random.seed(0)
    n, k = 2048, 2048
    w = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
    q, s, b = mx.quantize(w, group_size=64, bits=bits)
    x = (mx.random.normal((512, k)) * 0.1).astype(mx.bfloat16)
    ref = mx.quantized_matmul(x, q, s, b, transpose=True, group_size=64, bits=bits)
    out = nax_raw.matmul(x, q, s, b, bits=bits, group=64)
    part = nax_raw.matmul(x[:64], q, s, b, bits=bits, group=64)
    mx.eval(ref, out, part)
    err = rel(out, ref, mx)
    m_indep = bool(mx.array_equal(out[:64], part).item())
    print(
        json.dumps(dict(mode="raw", bits=bits, rel_err=err, m_independent=m_indep)),
        flush=True,
    )
    return err < 2e-2 and m_indep


def check_gather(bits: int, experts: int = 4) -> bool:
    import mlx.core as mx

    from yunshu_engine.kernels import nax_gather

    mx.random.seed(0)
    n, k, rows = 1024, 1024, 512
    w = (mx.random.normal((experts, n, k)) * 0.05).astype(mx.bfloat16)
    q, s, b = mx.quantize(w, group_size=64, bits=bits)
    x = (mx.random.normal((rows, k)) * 0.1).astype(mx.bfloat16)
    idx = mx.sort(mx.random.randint(0, experts, (rows,))).astype(mx.uint32)
    ref = mx.gather_qmm(
        x[:, None, :],
        q,
        s,
        b,
        rhs_indices=idx,
        transpose=True,
        group_size=64,
        bits=bits,
        sorted_indices=True,
    )[:, 0, :]
    out = nax_gather.gather(x, idx, q, s, b, bits=bits, group=64)
    half = nax_gather.gather(x[:256], idx[:256], q, s, b, bits=bits, group=64)
    mx.eval(ref, out, half)
    err = rel(out, ref, mx)
    # rows of the first half belong to the same experts in the same order; their bits must not depend on the call's rows
    same = bool(mx.array_equal(out[:256], half).item())
    print(
        json.dumps(
            dict(
                mode="gather",
                bits=bits,
                experts=experts,
                rel_err=err,
                rows_independent=same,
            )
        ),
        flush=True,
    )
    return err < 2e-2 and same


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    if a.dry_run:
        print(json.dumps(vars(a)))
        return 0
    check = check_raw if a.mode == "raw" else check_gather
    bad = 0
    for bits in a.bits:
        if a.mode == "gather":
            bad += not check_gather(
                bits, 4
            )  # < 8 experts: offsets is a constant-space input
            bad += not check_gather(bits, 16)
        else:
            bad += not check(bits)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
