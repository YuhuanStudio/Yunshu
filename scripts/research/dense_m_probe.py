"""P-2.1: at which row counts does MLX's stock dense (bf16) matmul stop depending on M?

A prefill span of M rows must compute each row exactly as a full chunk does. For every distinct dense (N, K) weight shape of
a checkpoint (safetensors headers, 2-D bf16 / f32 ``*.weight`` without ``*.scales``) this multiplies random rows by a random
weight at M = 1..chunk and compares each row with the same row of the full-chunk call (M = ``--chunk``). It reports, per
shape, the smallest M such that every probed M' >= M is bit-equal (``floor``), and every probed M below it that differs.
Exit 1 when a shape has no floor at or below the chunk. Run through gpuq (Metal).

With ``--quant`` it probes the checkpoint's quantized 2-D linears instead (MLX ``quantized_matmul`` of the layout's mode, bits and
group on random quantized weights).

usage: dense_m_probe.py --model DIR [--chunk 2048] [--quant]
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import Counter
from pathlib import Path


def probe_ms(chunk: int) -> list[int]:
    """The row counts to probe: single rows, small spans, then every multiple of 64 up to the chunk, plus off-grid sizes."""
    ms = {
        1,
        2,
        3,
        4,
        5,
        8,
        16,
        24,
        32,
        48,
        63,
        65,
        100,
        127,
        129,
        200,
        205,
        300,
        333,
        777,
        1025,
        1500,
        1999,
        2047,
    }
    ms.update(range(64, chunk + 1, 64))
    return sorted(m for m in ms if m <= chunk)


def floor_of(equal: dict[int, bool]) -> int | None:
    """The smallest M such that every probed M' >= M is equal; None when the largest M itself differs."""
    floor = None
    for m in sorted(equal, reverse=True):
        if not equal[m]:
            break
        floor = m
    return floor


def dense_shapes(model: Path) -> Counter:
    """Counter of (N, K) over the dense bf16 ``*.weight`` matrices of a checkpoint."""
    names: dict[str, tuple[tuple, str]] = {}
    for shard in sorted(model.glob("*.safetensors")):
        with open(shard, "rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
        for name, meta in header.items():
            if name != "__metadata__":
                names[name] = (tuple(meta["shape"]), meta["dtype"])
    out: Counter = Counter()
    for name, (shape, dtype) in names.items():
        if (
            not name.endswith(".weight")
            or len(shape) != 2
            or dtype not in ("BF16", "F32")
        ):
            continue
        if name[: -len(".weight")] + ".scales" in names:
            continue
        if "embed" in name and "per_layer" not in name:
            continue
        out[(shape[0], shape[1], dtype)] += 1
    return out


def quant_shapes(model: Path) -> Counter:
    """Counter of (N, K, mode, bits, group) over the quantized 2-D linears of a checkpoint."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from row_exact_shape_probe import enumerate_layouts

    out: Counter = Counter()
    for (mode, bits, group, n, k), count in enumerate_layouts(model).items():
        out[(n, k, mode, bits, group)] += count
    return out


def run(shapes: Counter, chunk: int, quant: bool = False) -> int:
    import mlx.core as mx
    import mlx.nn as nn

    bad = 0
    report = {}
    for key, count in sorted(shapes.items(), key=str):
        n, k = key[0], key[1]
        dt = mx.float32 if (not quant and key[2] == "F32") else mx.bfloat16
        mx.random.seed(n * 31 + k)
        w = (mx.random.normal((n, k)) * 0.05).astype(dt)
        x = (mx.random.normal((chunk, k)) * 0.5).astype(dt)
        if quant:
            _, _, mode, bits, group = key
            lin = nn.Linear(k, n, bias=False)
            lin.weight = w
            ql = nn.QuantizedLinear.from_linear(
                lin, group_size=group, bits=bits, mode=mode
            )
            mx.eval(ql.parameters())

            def call(rows, ql=ql):
                return ql(rows)

        else:
            wt = w.T

            def call(rows, wt=wt):
                return rows @ wt

        ref = call(x)
        mx.eval(ref)
        equal = {}
        for m in probe_ms(chunk):
            y = call(x[:m])
            equal[m] = bool(mx.array_equal(y, ref[:m]).item())
        fl = floor_of(equal)
        differs = [m for m, e in equal.items() if not e and (fl is None or m < fl)]
        report[str(key)] = {"count": count, "floor": fl, "differs": differs}
        if fl is None:
            bad += 1
        print(f"{key} x{count}: floor={fl} differs_below={differs}", flush=True)
    print(
        f"dense_m_probe done: {len(shapes)} shapes, {bad} without a floor", flush=True
    )
    return bad


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--quant", action="store_true")
    a = ap.parse_args()
    shapes = quant_shapes(Path(a.model)) if a.quant else dense_shapes(Path(a.model))
    if not shapes:
        print("no dense bf16 matrices found", file=sys.stderr)
        return 2
    return 1 if run(shapes, a.chunk, a.quant) else 0


if __name__ == "__main__":
    sys.exit(main())
