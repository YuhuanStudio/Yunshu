"""Research: does an explicit weight prefetch (touch the block PF groups ahead) speed the one-row lane kernel? Numerics untouched.

    python scripts/research/lane_prefetch.py [--shapes 9b|27b] [--depths 0 2 4 8]    (gpuq only; JSON per shape)

The tiled lane kernel's tensor op loads each (tile, 64-group) block (1 KB) straight from device memory, one group at a time per
simdgroup, so memory parallelism is bounded by resident simdgroups. A plain load of the block PF groups ahead, folded into a sink
the compiler cannot prove dead (never taken), brings the lines into cache early. Fails nonzero unless every output is bit-equal to depth 0.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HEAD = "  for (int g = g_begin; g < g_end; g++) {\n"
SINK = "  if (pf_sink == 0x9e3779b9u && M < 0) Y[0] = static_cast<bfloat>(1.0f);\n"
TAIL_NEEDLE = "  // K slices are added in slice order, one 16-row block at a time\n"
SHAPES = {
    "9b": {
        "mlp_up": (4096, 12288, 32),
        "mlp_down": (12288, 4096, 32),
        "gdn_qkv": (4096, 8192, 48),
        "attn_o": (4096, 4096, 96),
    },
    "27b": {
        "mlp_up": (5120, 17408, 24),
        "mlp_down": (17408, 5120, 24),
        "gdn_qkv": (5120, 10240, 40),
        "attn_o": (6144, 5120, 64),
    },
}


def prefetch_source(main: str, depth: int) -> str:
    """``main`` (tiled body) with a PF-group-ahead block touch per group; depth 0 returns it unchanged."""
    if depth <= 0:
        return main
    for needle in (HEAD, TAIL_NEEDLE):
        if main.count(needle) != 1:
            raise ValueError(f"source does not have exactly one {needle.strip()!r}")
    touch = (
        f"    if (g + {depth} < g_end)\n"
        f"      pf_sink ^= ((const device uint*)Wq)[(int64_t)(threadgroup_position_in_grid.x * KG + g + {depth}) * (NT * GS / 8) + lane * 8];\n"
    )
    out = main.replace(HEAD, "  uint pf_sink = 0;\n" + HEAD + touch)
    return out.replace(TAIL_NEEDLE, SINK + TAIL_NEEDLE)


def median_ms(fn, reps: int = 7) -> float:
    import mlx.core as mx

    mx.eval(fn())
    mx.synchronize()
    out = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        mx.synchronize()
        out.append((time.perf_counter() - t0) * 1e3)
    out.sort()
    return round(out[len(out) // 2], 3)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", choices=sorted(SHAPES), default="9b")
    ap.add_argument("--depths", type=int, nargs="+", default=[0, 2, 4, 8])
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 6])
    a = ap.parse_args()
    import mlx.core as mx

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
    from yunshu_engine.kernels.tensorfold import lane_qmm

    lane_qmm._resolve_variant()
    base_main = lane_qmm._MAIN_TILED
    ok = True
    mx.random.seed(0)
    for name, (k, n, copies) in SHAPES[a.shapes].items():
        w = mx.random.normal((n, k)).astype(mx.bfloat16)
        wq, sc, bi = mx.quantize(w, group_size=64, bits=4)
        wt = lane_qmm.tile_weight(wq, 32, 64, bits=4)
        sbt = lane_qmm.pack_scales(sc, bi)
        mx.eval(wt, sbt)
        ws = [(wt + 0, sbt + 0) for _ in range(copies)]
        mx.eval(ws)
        row: dict = {"shape": name, "K": k, "N": n}
        ref: dict[int, mx.array] = {}
        for depth in a.depths:
            lane_qmm._MAIN_TILED = prefetch_source(base_main, depth)
            lane_qmm._kernels.clear()
            lane_qmm._SS_OK.clear()
            for m in a.rows:
                x = (mx.random.normal((m, k), key=mx.random.key(m)) * 0.5).astype(
                    mx.bfloat16
                )
                mx.eval(x)
                y = lane_qmm.lane_matmul(x, wt, sbt, tiled=True)
                mx.eval(y)
                if depth == a.depths[0]:
                    ref[m] = y
                same = bool(mx.array_equal(y, ref[m]).item())
                ok &= same
                ms = median_ms(
                    lambda x=x: [
                        lane_qmm.lane_matmul(x, p, q, tiled=True) for p, q in ws
                    ]
                )
                row[f"d{depth}_M{m}"] = {
                    "ms_per_call_us": round(ms * 1e3 / copies, 1),
                    "same": same,
                }
        print(json.dumps(row), flush=True)
        ws = []
        mx.clear_cache()
    lane_qmm._MAIN_TILED = base_main
    print(json.dumps({"complete": True, "bit_equal": ok}), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
