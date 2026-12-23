"""B-548: quantized matmul on the M5 against exact fp32, with MLX's int8 activation path on and off.

For each shape (dense and routed, 4 and 8 bit): the relative error of ``quantized_matmul`` / ``gather_qmm``
against the CPU product on the dequantized weights, for fp32 and bf16 inputs, and its time. One child process per
``MLX_ENABLE_INT8_QMM`` setting; ``default`` leaves it unset. Run on gpuq.
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

SETTINGS = ("default", "0", "1")
# (experts or None, out, in, rows): a decode row, a prefill block, and the routed gather of an MoE layer
SHAPES = (
    (None, 2048, 2048, 1),
    (None, 2048, 2048, 512),
    (None, 512, 2048, 512),
    (256, 512, 2048, 512),
)


def relative_error(got: np.ndarray, want: np.ndarray) -> float:
    return float(np.linalg.norm(got - want) / max(float(np.linalg.norm(want)), 1e-12))


def child(out: Path):
    import mlx.core as mx

    result = []
    mx.random.seed(0)
    for experts, rows_out, width, rows in SHAPES:
        for bits in (4, 8):
            shape = (rows_out, width) if experts is None else (experts, rows_out, width)
            w, s, b = mx.quantize(
                mx.random.normal(shape) * 0.02, group_size=64, bits=bits
            )
            s, b = s.astype(mx.bfloat16), b.astype(mx.bfloat16)
            x = mx.random.normal((rows, width))
            picks = None
            if experts is not None:
                x = x[:, None, None, :]
                picks = mx.random.randint(0, experts, (rows, 8)).astype(mx.uint32)
            with mx.stream(mx.cpu):
                dense = mx.dequantize(
                    w, s, b, group_size=64, bits=bits, dtype=mx.float32
                )
                if experts is None:
                    want = mx.matmul(x, dense.T)
                else:
                    want = mx.gather_mm(x, dense.swapaxes(-1, -2), rhs_indices=picks)
                mx.eval(want)
            want = np.array(want)

            def run(a, w=w, s=s, b=b, bits=bits, picks=picks):
                if picks is None:
                    return mx.quantized_matmul(a, w, s, b, group_size=64, bits=bits)
                return mx.gather_qmm(
                    a, w, s, b, rhs_indices=picks, group_size=64, bits=bits
                )

            row = {
                "experts": experts,
                "out": rows_out,
                "in": width,
                "rows": rows,
                "bits": bits,
            }
            for name, dtype in (("fp32", mx.float32), ("bf16", mx.bfloat16)):
                a = x.astype(dtype)
                got = run(a)
                mx.eval(got)
                row[f"error_{name}"] = round(
                    relative_error(np.array(got.astype(mx.float32)), want), 6
                )
                times = []
                for _ in range(30):
                    start = time.perf_counter()
                    mx.eval(run(a))
                    times.append(time.perf_counter() - start)
                row[f"ms_{name}"] = round(1000 * float(np.median(times[5:])), 3)
            result.append(row)
            out.write_text(json.dumps(result, indent=1))
            print(json.dumps(row), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child(args.out)
        return
    args.out.parent.mkdir(parents=True, exist_ok=True)
    merged = {}
    for setting in SETTINGS:
        part = args.out.with_suffix(f".{setting}.json")
        env = dict(os.environ)
        env.pop("MLX_ENABLE_INT8_QMM", None)
        if setting != "default":
            env["MLX_ENABLE_INT8_QMM"] = setting
        print(json.dumps({"MLX_ENABLE_INT8_QMM": setting}), flush=True)
        subprocess.run(
            [sys.executable, __file__, "--out", str(part), "--child"],
            env=env,
            check=True,
        )
        merged[setting] = json.loads(part.read_text())
    args.out.write_text(json.dumps(merged, indent=1))


if __name__ == "__main__":
    main()
