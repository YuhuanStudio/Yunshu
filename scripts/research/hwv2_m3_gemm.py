"""HWV-2: what does a fixed-tile, row-invariant prefill GEMM cost against MLX's stock quantized matmul on a GPU without NAX?

Run on the M3 through ``scripts/dev/m3run --committed`` (relative cost of two non-NAX kernels on one device; never an absolute-speed claim).
Arms, same process, same weights, interleaved:
  A  stock   mx.quantized_matmul (what a non-NAX GPU runs)
  B  lane    blocks.linear.LaneLinear.lane_only: the portable lane kernel, row invariant, 512-row pieces
Per op: the served projection shapes (27B and Flash-Next) at M in ROWS; per arm the median of PAIRS interleaved calls, TFLOP/s, ratio B/A (throughput).
End to end: a projection stack of LAYERS layers at the 27B's shapes (GDN z -> out, MLP gate/up -> down, residual) at 2048 / 4096 rows.
Invariance: a prompt cut in two spans against one pass, bitwise, for both arms (the reason for the invariant arm).
Acceptance (written before the run): end-to-end ratio >= 0.80 at >= 2048 rows and every per-op ratio at M >= 512 >= 0.65.
Prints one JSON document on stdout.
"""

from __future__ import annotations

import json
import statistics
import sys
import time

OPS = [  # (label, N, K, bits)
    ("27b q/k/v 12288x5120 4b", 12288, 5120, 4),
    ("27b gate/up 17408x5120 4b", 17408, 5120, 4),
    ("27b down 5120x17408 5b", 5120, 17408, 5),
    ("27b k/v 1024x5120 4b", 1024, 5120, 4),
    ("27b GDN a/b 48x5120 5b (narrow)", 48, 5120, 5),
    ("fn attention 12288x2560 8b", 12288, 2560, 8),
    ("fn shared expert 640x2560 8b", 640, 2560, 8),
    ("fn hyper-connection 320x10240 8b", 320, 10240, 8),
]
ROWS = (64, 512, 2048, 4096)
PAIRS = 7
LAYERS = 8
E2E_ROWS = (2048, 4096)
OP_RATIO_MIN = 0.65
E2E_RATIO_MIN = 0.80


def ratio(time_stock: float, time_lane: float) -> float:
    """Throughput of the lane arm relative to stock (1.0 = equal, 0.5 = twice as slow)."""
    return time_stock / time_lane if time_lane > 0 else 0.0


def accept(per_op: list[dict], e2e: list[dict]) -> dict:
    """The acceptance rule on measured rows: each ``per_op`` row has ``rows`` and ``ratio``; each ``e2e`` row ``rows`` and ``ratio``."""
    worst_op = min((r["ratio"] for r in per_op if r["rows"] >= 512), default=None)
    e2e_ok = [r["ratio"] for r in e2e if r["rows"] >= 2048]
    ok = (
        bool(e2e_ok)
        and min(e2e_ok) >= E2E_RATIO_MIN
        and worst_op is not None
        and worst_op >= OP_RATIO_MIN
    )
    return {
        "adopt_invariant_simd_variant": ok,
        "worst_op_ratio_at_512_plus": worst_op,
        "e2e_ratio_min_at_2048_plus": min(e2e_ok) if e2e_ok else None,
        "rule": f"e2e >= {E2E_RATIO_MIN} at >= 2048 rows and every op >= {OP_RATIO_MIN} at >= 512 rows",
    }


def median_pairs(fn_a, fn_b, pairs: int) -> tuple[float, float]:
    ta, tb = [], []
    for i in range(pairs):
        order = (fn_a, fn_b) if i % 2 == 0 else (fn_b, fn_a)
        for fn in order:
            t0 = time.perf_counter()
            fn()
            dt = time.perf_counter() - t0
            (ta if fn is fn_a else tb).append(dt)
    return statistics.median(ta), statistics.median(tb)


def build(mx, nn, linear, n: int, k: int, bits: int):
    q = nn.QuantizedLinear(k, n, bias=False, group_size=64, bits=bits)
    q.scales = q.scales.astype(mx.bfloat16)
    q.biases = q.biases.astype(mx.bfloat16)
    lane = linear.LaneLinear.from_quantized(q)
    mx.eval(q.parameters(), lane.parameters())
    return q, lane


def main() -> int:
    import mlx.core as mx
    import mlx.nn as nn

    from yunshu_engine.blocks import linear
    from yunshu_engine.kernels import gpu_probe
    from yunshu_engine.kernels.tensorfold import lane_qmm

    info = gpu_probe.device_info()
    out: dict = {
        "device": {
            "name": info.get("device_name"),
            "architecture": info.get("architecture"),
        },
        "lane_ready": bool(lane_qmm.ready()),
        "per_op": [],
        "e2e": [],
        "invariance": [],
    }
    if not out["lane_ready"]:
        print(json.dumps(out))
        return 1
    per_op = []
    for label, n, k, bits in OPS:
        q, lane = build(mx, nn, linear, n, k, bits)
        for m in ROWS:
            x = mx.random.normal((m, k)).astype(mx.bfloat16)
            mx.eval(x)

            def a(q=q, x=x):
                mx.eval(q(x))

            def b(lane=lane, x=x):
                mx.eval(lane.lane_only(x))

            a(), b()  # warm (kernel compile)
            ta, tb = median_pairs(a, b, PAIRS)
            flops = 2.0 * m * n * k
            row = {
                "op": label,
                "rows": m,
                "stock_ms": round(ta * 1e3, 3),
                "lane_ms": round(tb * 1e3, 3),
                "stock_tflops": round(flops / ta / 1e12, 2),
                "lane_tflops": round(flops / tb / 1e12, 2),
                "ratio": round(ratio(ta, tb), 3),
            }
            per_op.append(row)
            print(json.dumps(row), file=sys.stderr, flush=True)
        # invariance: a cut at half the rows against the single pass
        m = 2048
        x = mx.random.normal((m, k)).astype(mx.bfloat16)
        full_s, full_l = q(x), lane.lane_only(x)
        cut_s = mx.concatenate([q(x[:1024]), q(x[1024:])])
        cut_l = mx.concatenate([lane.lane_only(x[:1024]), lane.lane_only(x[1024:])])
        out["invariance"].append(
            {
                "op": label,
                "stock_cut_equal": bool(mx.array_equal(full_s, cut_s).item()),
                "lane_cut_equal": bool(mx.array_equal(full_l, cut_l).item()),
            }
        )
        del q, lane
        mx.clear_cache()
    out["per_op"] = per_op

    layers = []
    for _ in range(LAYERS):
        layers.append(
            {
                "z": build(mx, nn, linear, 6144, 5120, 4),
                "o": build(mx, nn, linear, 5120, 6144, 5),
                "g": build(mx, nn, linear, 17408, 5120, 4),
                "u": build(mx, nn, linear, 17408, 5120, 4),
                "d": build(mx, nn, linear, 5120, 17408, 4),
            }
        )
    for m in E2E_ROWS:
        x0 = mx.random.normal((m, 5120)).astype(mx.bfloat16)
        mx.eval(x0)

        def stack(use_lane: bool):
            h = x0
            for L in layers:
                f = (
                    (lambda p, v: p[1].lane_only(v))
                    if use_lane
                    else (lambda p, v: p[0](v))
                )
                h = h + f(L["o"], f(L["z"], h))
                h = h + f(L["d"], nn.silu(f(L["g"], h)) * f(L["u"], h))
            mx.eval(h)

        stack(False), stack(True)
        ta, tb = median_pairs(lambda: stack(False), lambda: stack(True), 5)
        row = {
            "rows": m,
            "layers": LAYERS,
            "stock_ms": round(ta * 1e3, 1),
            "lane_ms": round(tb * 1e3, 1),
            "ratio": round(ratio(ta, tb), 3),
        }
        out["e2e"].append(row)
        print(json.dumps(row), file=sys.stderr, flush=True)
    out["verdict"] = accept(out["per_op"], out["e2e"])
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0] + "/python")
    sys.exit(main())
