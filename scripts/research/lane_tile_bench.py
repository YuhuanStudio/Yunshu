"""Tail-projection microbenchmark (K-05): the 27B's 64-row split-invariant tail projection
(``nax_prefill.split_matmul``: MLX's NAX qmm arithmetic, bm 64, bn 64, lane loader) against other tile
configurations of the SAME arithmetic, on the real projection shapes.

Per shape and tile config: median time of one call over rotating weight copies (so the weights stream from
memory, not the system cache), effective weight GB/s, and whether the output is bit-equal to the production
tile (bm 64, bn 64, wm 2, wn 2). Also the stock ``mx.quantized_matmul`` (M=64) and the lane qmm (M=1, 8, 16,
32, 64) for reference. Run through gpuq. Usage: lane_tile_bench.py --out F.json [--copies 12] [--iters 12]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import mlx.core as mx

from yunshu_engine.kernels import nax_prefill
from yunshu_engine.kernels.tensorfold import lane_qmm

# (name, k, n, bits): the 27B's tail projections (hidden 5120, intermediate 17408, GDN qkv 10240, z 6144, out 6144)
SHAPES = [
    ("mlp_gate_up", 5120, 17408, 4),
    ("mlp_down", 17408, 5120, 5),
    ("gdn_qkv", 5120, 10240, 4),
    ("gdn_z", 5120, 6144, 5),
    ("gdn_out", 6144, 5120, 5),
    ("attn_q", 5120, 12288, 4),
]
# (bm, bn, wm, wn)
TILES = [
    (64, 64, 2, 2),
    (64, 32, 4, 1),
    (64, 32, 2, 1),
    (64, 64, 4, 1),
    (64, 64, 1, 4),
    (64, 64, 2, 1),
    (64, 128, 2, 2),
    (32, 64, 2, 2),
    (128, 64, 2, 2),
    (128, 64, 4, 1),
    (128, 32, 4, 1),
]


def timed(fn, iters):
    ts = []
    for i in range(iters):
        t = time.perf_counter()
        mx.eval(fn(i))
        ts.append((time.perf_counter() - t) * 1e3)
    return statistics.median(ts[2:] if len(ts) > 4 else ts)


def batch(fn, copies, iters):
    """Per-call ms with ``copies`` calls (distinct weights) in one eval: launch and sync overhead amortized."""
    ts = []
    for _ in range(iters):
        t = time.perf_counter()
        mx.eval([fn(i) for i in range(copies)])
        ts.append((time.perf_counter() - t) * 1e3 / copies)
    return statistics.median(ts[2:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--copies", type=int, default=12)
    ap.add_argument("--iters", type=int, default=12)
    a = ap.parse_args()
    nax_prefill.enable()
    out = {"rows": []}
    # streaming floor: sum a large uint32 array
    big = mx.random.randint(0, 2**31 - 1, (a.copies, 2**26)).astype(mx.uint32)
    mx.eval(big)
    t = batch(lambda i: mx.sum(big[i]), a.copies, a.iters)
    bw = 2**26 * 4 / (t * 1e-3) / 1e9
    out["stream_gbs"] = round(bw, 1)
    print("stream GB/s", out["stream_gbs"], flush=True)
    for name, k, n, bits in SHAPES:
        ws = []
        for c in range(a.copies):
            w = mx.random.normal((n, k)).astype(mx.bfloat16)
            q, s, b = mx.quantize(w, group_size=64, bits=bits)
            ws.append((q, s, b))
        mx.eval(ws)
        wbytes = n * k * bits / 8 + n * (k // 64) * 4
        floor_ms = wbytes / (bw * 1e9) * 1e3
        x = mx.random.normal((64, k)).astype(mx.bfloat16)
        mx.eval(x)
        tiled = [
            (lane_qmm.tile_weight(q, 32, 64, bits=bits), lane_qmm.pack_scales(s, b))
            for q, s, b in ws
        ]
        mx.eval(tiled)
        # production tile
        ref = nax_prefill.split_matmul(x, tiled[0][0], tiled[0][1], bits=bits)
        mx.eval(ref)
        rec = {
            "shape": name,
            "k": k,
            "n": n,
            "bits": bits,
            "floor_ms": round(floor_ms, 3),
            "tiles": {},
        }
        rec["stock_qmm_m64_ms"] = round(
            batch(
                lambda i: mx.quantized_matmul(
                    x,
                    ws[i][0],
                    ws[i][1],
                    ws[i][2],
                    transpose=True,
                    group_size=64,
                    bits=bits,
                ),
                a.copies,
                a.iters,
            ),
            3,
        )
        for m in (1, 8, 16, 32, 64):
            xm = x[:m]
            try:
                rec[f"lane_m{m}_ms"] = round(
                    batch(
                        lambda i: lane_qmm.lane_matmul(
                            xm, tiled[i][0], tiled[i][1], tiled=True, group=64
                        ),
                        a.copies,
                        a.iters,
                    ),
                    3,
                )
            except Exception as e:  # noqa: BLE001
                rec[f"lane_m{m}_ms"] = f"err {type(e).__name__}"
        for bm, bn, wm, wn in TILES:
            key = f"{bm}x{bn}_{wm}x{wn}"
            try:
                fn = nax_prefill.make(
                    mx,
                    x,
                    tiled[0][0],
                    None,
                    None,
                    bits=bits,
                    bm=bm,
                    bn=bn,
                    wm=wm,
                    wn=wn,
                    sbt=tiled[0][1],
                )
                y = fn()
                mx.eval(y)
                equal = bool(mx.array_equal(y, ref).item())
                t = batch(
                    lambda i: nax_prefill.make(
                        mx,
                        x,
                        tiled[i][0],
                        None,
                        None,
                        bits=bits,
                        bm=bm,
                        bn=bn,
                        wm=wm,
                        wn=wn,
                        sbt=tiled[i][1],
                    )(),
                    a.copies,
                    a.iters,
                )
                rec["tiles"][key] = {
                    "ms": round(t, 3),
                    "gbs": round(wbytes / (t * 1e-3) / 1e9, 1),
                    "bit_equal": equal,
                }
            except Exception as e:  # noqa: BLE001
                rec["tiles"][key] = {"error": f"{type(e).__name__}: {str(e)[:120]}"}
        out["rows"].append(rec)
        print(json.dumps(rec), flush=True)
    out["complete"] = True
    with open(a.out, "w") as f:
        json.dump(out, f)
    print("complete: true")


if __name__ == "__main__":
    main()
