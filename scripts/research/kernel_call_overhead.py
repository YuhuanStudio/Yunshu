"""Host CPU cost per custom-kernel call: plain MLX op vs bare mx.fast.metal_kernel vs our tf_flash_next wrapper.

Graph build (lazy, no eval) and async_eval encode are timed separately, per call, over N calls in one graph.
Run only through gpuq:  python scripts/research/kernel_call_overhead.py --src <worktree> [--n 400] [--out f.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path


def per_call_us(total_s: float, n: int) -> float:
    return round(total_s / max(1, n) * 1e6, 3)


def median_us(samples: list[float], n: int) -> float:
    return per_call_us(statistics.median(samples), n)


def timed_build_encode(make, n: int, reps: int) -> dict:
    """make(i) -> array. Time building n nodes (lazy), then mx.async_eval(all) = encode; then drain."""
    import mlx.core as mx

    build, enc = [], []
    for _ in range(reps):
        t0 = time.perf_counter()
        outs = [make(i) for i in range(n)]
        t1 = time.perf_counter()
        mx.async_eval(outs)
        t2 = time.perf_counter()
        mx.eval(outs)
        build.append(t1 - t0)
        enc.append(t2 - t1)
    return {"build_us": median_us(build, n), "encode_us": median_us(enc, n)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--out")
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.src) / "python"))
    import mlx.core as mx

    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import base, hc

    rows, streams, dims = 1, 4, 2048
    h = mx.random.normal((rows, streams * dims)).astype(mx.bfloat16)
    br = mx.random.normal((rows, dims)).astype(mx.bfloat16)
    inj = mx.random.normal((streams,)).astype(mx.float32)
    mx.eval(h, br, inj)
    n, reps = args.n, args.reps
    out: dict = {"n": n}

    def plain(i):
        return h + br[:, :1]

    tiny = mx.fast.metal_kernel(
        name="tiny_probe",
        input_names=["A"],
        output_names=["O"],
        source="uint i = thread_position_in_grid.x; O[i] = A[i];",
    )

    def bare_tiny(i):
        return tiny(
            inputs=[h],
            grid=(h.size, 1, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[h.shape],
            output_dtypes=[mx.bfloat16],
        )[0]

    # same big source/header as the real hc_norm, called bare (header+source strings as the wrapper builds them)
    k = base.kernel("q4_hc_norm_plain", lambda: "", ["H", "INJ", "BR"], ["HN", "SSP"])
    del k

    def wrapped(i):
        return hc.hc_norm(
            h, streams=streams, write_back="plain", branch=(br,), inject=inj
        )[0]

    # bare call into the very same compiled kernel object the wrapper cached
    wrapped(0)
    mx.eval(wrapped(0))
    kern = base._kernels["q4_hc_norm_plain"]
    ((key, run),) = list(kern.compiled.items())[:1]
    tpl = [("S", streams), ("D", dims)]
    # the compiled kernel already has constants embedded via source; call it as the wrapper does

    def bare_same(i):
        return run(
            inputs=[h, inj, br],
            grid=(dims, rows, 1),
            threadgroup=(256, 1, 1),
            output_shapes=[(rows, streams * dims), (rows, dims // 256, streams)],
            output_dtypes=[mx.bfloat16, mx.float32],
        )[0]

    cases = {
        "plain_mlx_add": plain,
        "bare_tiny_kernel": bare_tiny,
        "bare_hc_norm_kernel": bare_same,
        "wrapper_hc_norm": wrapped,
    }
    # a chain of CHAIN kernels in one function, run eagerly and under mx.compile: the build cost per kernel of each
    CHAIN = 40

    def chain(x):
        for _ in range(CHAIN):
            x = hc.hc_norm(
                x, streams=streams, write_back="plain", branch=(br,), inject=inj
            )[0]
        return x

    compiled = mx.compile(chain)
    mx.eval(chain(h), compiled(h))
    for name, fn in (("chain_eager", chain), ("chain_compiled", compiled)):
        build, enc = [], []
        for _ in range(reps):
            t0 = time.perf_counter()
            outs = [fn(h) for _ in range(n // CHAIN)]
            t1 = time.perf_counter()
            mx.async_eval(outs)
            t2 = time.perf_counter()
            mx.eval(outs)
            build.append(t1 - t0)
            enc.append(t2 - t1)
        out[name] = {"build_us": median_us(build, n), "encode_us": median_us(enc, n)}
        print(name, out[name], flush=True)
    for name, fn in cases.items():
        mx.eval(fn(0))
        out[name] = timed_build_encode(fn, n, reps)
        print(name, out[name], flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
