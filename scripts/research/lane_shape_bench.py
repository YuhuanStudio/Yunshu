#!/usr/bin/env python3
"""One-row projection kernel time per shape: the lane matmul at each split-K against MLX's stock quantized matmul.

Weights rotate over enough distinct copies (>= ``--mb`` MiB per shape) that every call reads cold weights, as the
decode step does over a 20 GB model; calls are independent and evaluated together, so the figure is per-call GPU
time at dispatch cadence. Output: one JSON row per (name, N, K). Exits nonzero when a shape has no timing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

# Qwen3.5-35B-A3B decoder projections (hidden 2048), 4-bit group 64
SHAPES = {
    "gdn_qkv": (8192, 2048),
    "gdn_z": (4096, 2048),
    "gdn_out": (2048, 4096),
    "attn_q": (8192, 2048),
    "attn_kv": (512, 2048),
    "attn_o": (2048, 4096),
    "shared_gate_up": (512, 2048),
    "shared_down": (2048, 512),
    "router": (256, 2048),
    "lm_head": (248320, 2048),
}

# Qwen3.8-27B (hidden 5120, intermediate 17408) dense projections, 4-bit group 64
SHAPES_27B = {
    "d27_gdn_qkv": (10240, 5120),
    "d27_gdn_z": (6144, 5120),
    "d27_gdn_out": (5120, 6144),
    "d27_attn_q": (12288, 5120),
    "d27_attn_kv": (1024, 5120),
    "d27_attn_o": (5120, 6144),
    "d27_mlp_gate_up": (17408, 5120),
    "d27_mlp_down": (5120, 17408),
}


def copies_for(n: int, k: int, mb: int) -> int:
    """Distinct weight copies so that the rotation covers at least ``mb`` MiB of 4-bit weight."""
    per = n * k // 2
    return max(4, -(-(mb << 20) // per))


def main() -> int:
    import mlx.core as mx

    from yunshu_engine.kernels.tensorfold import lane_qmm

    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=int, default=256)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--shapes", choices=["35b", "27b"], default="35b")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if not lane_qmm.ready():
        sys.exit("lane_qmm not ready on this device")
    from metalrt_step_profile import DYLIB, Tracer

    tracer = Tracer(DYLIB)
    rows = []
    for name, (n, k) in (SHAPES if a.shapes == "35b" else SHAPES_27B).items():
        c = copies_for(n, k, a.mb)
        ws = []
        for i in range(c):
            w = mx.random.normal((n, k), key=mx.random.key(i)).astype(mx.bfloat16)
            q, s, b = mx.quantize(w, group_size=64, bits=4)
            tiled = n % lane_qmm.NT == 0
            ws.append(
                (
                    q,
                    s,
                    b,
                    lane_qmm.tile_weight(q, lane_qmm.NT, 64, bits=4) if tiled else q,
                    lane_qmm.pack_scales(s, b),
                    tiled,
                )
            )
        mx.eval([t for w in ws for t in w[:5]])
        x = mx.random.normal((1, k)).astype(mx.bfloat16)
        mx.eval(x)
        variants = {
            "stock": lambda w: mx.quantized_matmul(
                x, w[0], w[1], w[2], transpose=True, group_size=64, bits=4
            )
        }
        default_sk = lane_qmm.split_k(n, k)
        from yunshu_engine.kernels import lane_qmv

        if lane_qmv.supports(n, k, 4, 64, n % lane_qmv.NT == 0):
            for sk in (1, 2, 4, 8):
                variants[
                    f"qmv_sk{sk}" + ("*" if sk == lane_qmv.split_k(n, k) else "")
                ] = lambda w, sk=sk: lane_qmv.qmv_one(x, w[3], w[4], n, k, sk)
        for sk in (1, 2, 4, 8):
            variants[f"lane_sk{sk}" + ("*" if sk == default_sk else "")] = (
                lambda w, sk=sk: lane_qmm.lane_matmul(
                    x, w[3], w[4], tiled=w[5], sk=sk, group=64
                )
            )
        for vname, fn in variants.items():
            try:
                for _ in range(2):
                    mx.eval([fn(w) for w in ws])
            except Exception as e:  # noqa: BLE001 - an sk the kernel refuses for this shape
                rows.append(
                    {
                        "name": name,
                        "N": n,
                        "K": k,
                        "variant": vname,
                        "error": str(e)[:80],
                    }
                )
                continue
            times = []
            for _ in range(a.reps):
                mx.synchronize()
                tracer.cap_begin()
                outs = [fn(w) for w in ws[:16]]
                mx.eval(outs)
                mx.synchronize()
                if tracer.cap_end() == 0:
                    raise RuntimeError("capture recorded zero dispatches")
                # replayed kernel time of the captured dispatches (host encode excluded)
                times.append(
                    sum(r["total_us"] for r in tracer.profile(30)["top"]) / len(outs)
                )
            err = None
            if vname.startswith("qmv"):
                ref = variants["stock"](ws[0]).astype(mx.float32)
                err = float(mx.max(mx.abs(fn(ws[0]).astype(mx.float32) - ref)).item())
            rows.append(
                {
                    "name": name,
                    "N": n,
                    "K": k,
                    "variant": vname,
                    "us_per_call": round(statistics.median(times), 2),
                    "copies": c,
                    "max_err_vs_stock": err,
                }
            )
            print(json.dumps(rows[-1]), flush=True)
        del ws
        mx.clear_cache()
    a.out.write_text(json.dumps(rows, indent=1))
    if not any("us_per_call" in r for r in rows):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
