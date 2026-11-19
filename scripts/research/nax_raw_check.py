"""K-5: the raw-layout fixed-tile NAX quantized matmul on the real Flash-Next projection shapes.

For every distinct dense projection shape of a checkpoint (N, K, bits, group; read from the safetensors headers and the
per-module quantization config) and M in --rows, against MLX's stock quantized_matmul:
  tflops   the fixed-tile kernel's and the stock kernel's TFLOP/s (median of --reps calls),
  err      max |nax_raw - stock| relative to max |stock| (both are bf16 outputs of the same quantized weights),
  invariant  every 64-row block of the M-row call equals that block computed alone (bit for bit),
  m_indep  rows 0..63 of the M-row call equal the same rows computed at M = 64 (the one fixed tile, any M).
Prints one line per (shape, M); exit 1 when a call is not invariant. Needs NAX hardware (M5): a failed job is a finding.

usage: nax_raw_check.py --model <checkpoint dir> [--rows 512,2048,8192] [--reps 5] [--max-shapes 40]
"""

from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import struct
import sys
import time
from collections import Counter

SKIP = ("switch_mlp", "ngram", "ple_embedding", "embed_tokens", "lm_head", "mtp")


def shapes_of(model_dir: str) -> Counter:
    """Counter of (N, K, bits, group) over the dense quantized projections of the decoder layers."""
    with open(f"{model_dir}/config.json") as fh:
        config = json.load(fh)
    quant = (
        config.get("quantization")
        or config.get("text_config", {}).get("quantization")
        or {}
    )
    default = (int(quant.get("bits", 4)), int(quant.get("group_size", 64)))
    counts: Counter = Counter()
    for path in sorted(glob.glob(f"{model_dir}/*.safetensors")):
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            header = json.loads(fh.read(n))
        for name, meta in header.items():
            if name == "__metadata__" or not name.endswith(".weight"):
                continue
            base = name[: -len(".weight")]
            if (
                "layers." not in base
                or any(s in base for s in SKIP)
                or f"{base}.scales" not in header
            ):
                continue
            override = quant.get(base) or quant.get(
                re.sub(r"^language_model\.", "", base)
            )
            bits, group = (
                (int(override["bits"]), int(override["group_size"]))
                if isinstance(override, dict)
                else default
            )
            rows, words = meta["shape"]
            counts[(int(rows), int(words) * 32 // bits, bits, group)] += 1
    return counts


def tflops(m: int, n: int, k: int, ms: float) -> float:
    return 2.0 * m * n * k / (ms * 1e-3) / 1e12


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
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="512,2048,8192")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--max-shapes", type=int, default=40)
    a = ap.parse_args()
    import mlx.core as mx
    import numpy as np

    from yunshu_engine.kernels import nax_prefill, nax_raw

    print(f"nax_prefill.enable(): {nax_prefill.enable()}", flush=True)
    rows = [int(r) for r in a.rows.split(",")]
    rng = np.random.default_rng(1)
    bad = 0
    shapes = shapes_of(a.model).most_common(a.max_shapes)
    for (n, k, bits, group), count in shapes:
        words = k * bits // 32
        w = mx.array(rng.integers(0, 2**32, size=(n, words), dtype=np.uint32))
        s = mx.array(
            (rng.standard_normal((n, k // group)) * 0.02).astype("float32")
        ).astype(mx.bfloat16)
        b = mx.array(
            (rng.standard_normal((n, k // group)) * 0.02).astype("float32")
        ).astype(mx.bfloat16)
        mx.eval(w, s, b)
        for m in rows:
            if not nax_raw.eligible(m, k, n, bits, group):
                print(
                    f"N={n} K={k} {bits}b/g{group} x{count} M={m}: not eligible",
                    flush=True,
                )
                continue
            x = mx.array((rng.standard_normal((m, k)) * 0.5).astype("float32")).astype(
                mx.bfloat16
            )
            mx.eval(x)

            def raw(xx=x):
                mx.eval(nax_raw.matmul(xx, w, s, b, bits=bits, group=group))

            def stock(xx=x):
                mx.eval(
                    mx.quantized_matmul(
                        xx, w, s, b, transpose=True, group_size=group, bits=bits
                    )
                )

            t_raw, t_stock = median_ms(raw, a.reps), median_ms(stock, a.reps)
            y = nax_raw.matmul(x, w, s, b, bits=bits, group=group)
            ref = mx.quantized_matmul(
                x, w, s, b, transpose=True, group_size=group, bits=bits
            )
            err = float(
                mx.abs(y.astype(mx.float32) - ref.astype(mx.float32)).max().item()
            ) / max(float(mx.abs(ref.astype(mx.float32)).max().item()), 1e-9)
            blocks = 0
            for lo in range(0, m, 64):
                alone = nax_raw.matmul(x[lo : lo + 64], w, s, b, bits=bits, group=group)
                blocks += int((y[lo : lo + 64] != alone).any().item())
            first = nax_raw.matmul(x[:64], w, s, b, bits=bits, group=group)
            m_indep = bool((y[:64] == first).all().item())
            bad += bool(blocks or not m_indep)
            print(
                f"N={n:<6d} K={k:<6d} {bits}b/g{group:<3d} x{count:<3d} M={m:<5d} "
                f"raw {tflops(m, n, k, t_raw):6.1f} stock {tflops(m, n, k, t_stock):6.1f} TFLOP/s "
                f"(raw/stock {t_stock / t_raw:4.2f})  err {err:.2e}  blocks-differing {blocks}  m_indep {m_indep}",
                flush=True,
            )
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
