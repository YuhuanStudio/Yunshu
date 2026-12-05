"""The HC decode up launch (oMLX hc_fused v2) on synthetic weights, timed in whatever Python / MLX build runs it (GPU; submit through gpuq).

    python hc_up_microbench.py --kernels PATH/hc_decode.py --out OUT.json [--layers 40] [--calls 400] [--ballast-gb 0]

Isolates the environment from the checkpoint: the same kernel source (loaded by path, so the oMLX venv can run it too), the shapes of
Qwen4-35B-A3B (hidden 2048, 4 streams, low rank 256, 8-bit up projection, group size 64), random weights. ``--layers`` distinct weight sets
are used round robin so every call reads weights that are cold in the cache, as a decode step does. Reports microseconds per call
(pipelined, one sync at the end, median of 3 rounds) with the MLX version and device. ``--ballast-gb`` holds that much extra resident
memory first (memory-pressure check). Exits nonzero on a non-finite output.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import statistics
import time
from pathlib import Path


class Quantized(dict):
    """The three arrays and the two attributes the kernel launchers read from a quantized projection."""

    def __init__(self, mx, n: int, k: int, bits: int, gs: int, dtype):
        super().__init__(
            weight=mx.random.randint(0, 2**31 - 1, (n, k * bits // 32)).astype(
                mx.uint32
            ),
            scales=(mx.random.uniform(shape=(n, k // gs)) * 0.02 + 0.01).astype(dtype),
            biases=(mx.random.uniform(shape=(n, k // gs)) * 0.02 - 0.01).astype(dtype),
        )
        self.bits, self.group_size = bits, gs


def median_us(samples: list[float]) -> float:
    return statistics.median(samples)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernels", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--layers", type=int, default=40)
    ap.add_argument("--calls", type=int, default=400)
    ap.add_argument("--ballast-gb", type=float, default=0.0)
    args = ap.parse_args()

    import mlx.core as mx

    spec = importlib.util.spec_from_file_location("hc_decode_probe", args.kernels)
    hc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(hc)

    rows, streams, hidden, low = 1, 4, 2048, 256
    width, dt = streams * hidden, mx.bfloat16
    ballast = None
    if args.ballast_gb:
        ballast = mx.zeros((int(args.ballast_gb * 2**30 // 2),), dtype=dt)
        mx.eval(ballast)
    ups = [Quantized(mx, width, low, 8, 64, dt) for _ in range(args.layers)]
    for up in ups:
        mx.eval(*up.values())
    normed = mx.random.normal((rows, width)).astype(dt)
    parts = mx.random.normal((rows, 4, low + streams)).astype(mx.float32)
    mx.eval(normed, parts)

    def call(i: int):
        return hc._kernel_up_mix(
            normed, parts, rows, streams, hidden, low, dt, ups[i % len(ups)], True
        )

    mixed, inj = call(0)
    mx.eval(mixed, inj)
    if not bool(mx.isfinite(mixed.astype(mx.float32)).all().item()):
        print("FAIL: non-finite up output", flush=True)
        return 1
    rounds = []
    for _ in range(3):
        mx.synchronize()
        t = time.perf_counter()
        for i in range(args.calls):
            mx.async_eval(*call(i))
        mx.synchronize()
        rounds.append((time.perf_counter() - t) / args.calls * 1e6)
    out = {
        "mlx": mx.__version__,
        "file": mx.__file__,
        "device": str(mx.device_info().get("architecture", "")),
        "ballast_gb": args.ballast_gb,
        "layers": args.layers,
        "up_us": median_us(rounds),
        "up_us_rounds": rounds,
    }
    del ballast
    interposer = os.environ.get("DYLD_INSERT_LIBRARIES", "")
    if "metalrt_trace" in interposer:
        # per-kernel GPU time of one pass over every layer's weights, by the interposer's replay (the same method as the served capture)
        lib = ctypes.CDLL(interposer.split(":")[0])
        lib.metalrt_cap_end.restype = ctypes.c_int
        lib.metalrt_profile.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        mx.synchronize()
        lib.metalrt_cap_begin()
        for i in range(args.layers * 3):
            mx.async_eval(*call(i))
        mx.synchronize()
        n = lib.metalrt_cap_end()
        buf = ctypes.create_string_buffer(1 << 20)
        m = lib.metalrt_profile(50, buf, 1 << 20)
        prof = json.loads(buf.raw[:m].decode())
        top = [r for r in prof.get("top", []) if "hc_decode_up" in r["name"]]
        out["replay_dispatches"] = n
        out["replay_up_us_per_call"] = (
            top[0]["total_us"] / top[0]["count"] if top else None
        )
    print(json.dumps(out), flush=True)
    args.out.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
