"""Prompt-tail (1..48 rows) LANE kernel vs the NAX M64 padded tile on the 27B projections (run only via gpuq).

Both arms use the same lane-tiled weights; weights are streamed (--copies distinct copies, cycled).
LANE = LaneLinear._rows (the tail route), NAX = nax_prefill.split_matmul (pad to 64 rows).

    python scripts/research/tail_lane_vs_nax.py --output out.jsonl
"""

import argparse
import json
import sys
import time
from pathlib import Path

# (name, N, K, bits, layers) -- layers per NAX_COVERAGE.md (down: 64 layers split by bit width unknown, both given)
SHAPES = [
    ("mlp.gate_up", 17408, 5120, 4, 128),
    ("mlp.down4", 5120, 17408, 4, 64),
    ("mlp.down5", 5120, 17408, 5, 64),
    ("gdn.qkv", 10240, 5120, 4, 48),
    ("gdn.z", 6144, 5120, 5, 48),
    ("gdn.out5", 5120, 6144, 5, 48),
    ("attn.q", 12288, 5120, 4, 16),
    ("attn.kv", 1024, 5120, 4, 32),
    ("attn.o", 5120, 6144, 4, 16),
]
ROWS = [1, 2, 4, 8, 9, 16, 24, 32, 40, 48]


def summarize(times: list[float]) -> float:
    ts = sorted(t for t in times if t > 0)
    return ts[len(ts) // 2]


def model_total_ms(per_shape_ms: dict[str, float]) -> dict[str, float]:
    """Sum of ms x layers; the down projection counted once (min/max over its bit width)."""
    lay = {n: L for n, _, _, _, L in SHAPES}
    base = sum(
        per_shape_ms[n] * lay[n] for n in per_shape_ms if not n.startswith("mlp.down")
    )
    d = [per_shape_ms[n] * lay[n] for n in per_shape_ms if n.startswith("mlp.down")]
    return (
        {"low": base + min(d), "high": base + max(d)}
        if d
        else {"low": base, "high": base}
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rows", type=int, nargs="+", default=ROWS)
    ap.add_argument("--copies", type=int, default=12)
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--shapes", nargs="*", default=None)
    a = ap.parse_args()

    import mlx.core as mx
    import mlx.nn as nn

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from yunshu_engine.blocks import linear as lane_linear
    from yunshu_engine.kernels import nax_prefill
    from yunshu_engine.kernels.tensorfold import lane_qmm

    a.output.parent.mkdir(parents=True, exist_ok=True)
    out = a.output.open("a")
    first = True
    for name, n, k, bits, _layers in SHAPES:
        if a.shapes and name not in a.shapes:
            continue
        lins = []
        for _ in range(a.copies):
            w = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
            q = nn.QuantizedLinear.from_linear(
                nn.Linear(k, n, bias=False), group_size=64, bits=bits
            )
            q.weight, q.scales, q.biases = mx.quantize(w, group_size=64, bits=bits)
            mx.eval(q.parameters())
            lins.append(lane_linear.LaneLinear.from_quantized(q))
        mx.eval([m.parameters() for m in lins])
        if not lins[0].tiled:
            raise SystemExit(f"{name}: weight not lane-tiled, NAX arm invalid")
        for m in a.rows:
            x = (mx.random.normal((m, k)) * 0.5).astype(mx.bfloat16)
            mx.eval(x)
            arms = {
                "lane": lambda i: lins[i]._rows(x),
                "nax": lambda i: nax_prefill.split_matmul(
                    x, lins[i].weight, lins[i].sbt, bits=bits
                ),
            }
            row = {"shape": name, "n": n, "k": k, "bits": bits, "m": m}
            for arm, fn in arms.items():
                for i in range(a.copies):
                    mx.eval(fn(i))
                times = []
                for _ in range(a.iters):
                    lane_qmm._xs_cache.clear()
                    ys = [fn(i) for i in range(a.copies)]
                    mx.synchronize()
                    t0 = time.perf_counter()
                    mx.eval(ys)
                    times.append((time.perf_counter() - t0) / a.copies)
                row[f"{arm}_ms"] = summarize(times) * 1e3
            ya, yb = arms["lane"](0), arms["nax"](0)
            d = mx.abs(ya.astype(mx.float32) - yb.astype(mx.float32))
            row["max_abs_diff"] = float(d.max().item())
            row["bits_equal"] = bool(mx.array_equal(ya, yb).item())
            row["ratio_nax_over_lane"] = row["nax_ms"] / row["lane_ms"]
            if first and not (row["lane_ms"] > 0 and row["nax_ms"] > 0):
                raise SystemExit(f"first rep invalid: {row}")
            first = False
            out.write(json.dumps(row) + "\n")
            out.flush()
            print(json.dumps(row), flush=True)
    print("complete: true")


if __name__ == "__main__":
    main()
