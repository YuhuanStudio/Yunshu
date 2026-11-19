"""Per-layer GDN core time: the upstream step kernel (mlx-vlm's current dispatch) vs mx.fast.gated_delta_update (research).

One Qwen3.8-27B-shaped layer (B=1, Hk=16, Hv=48, Dk=Dv=128), bf16 q/k/v, fp32 gates and state; median of --reps timed calls per length.
The 10-02 commit measured step 6.5 ms vs chunked 2.4 ms at T=4096 on the step kernel of that day; this is today's step kernel.

usage: gdn_step_vs_chunked_timing.py [--lengths 1024,4096,8192] [--reps 15]"""

from __future__ import annotations

import argparse
import statistics
import time

import mlx.core as mx


def timed(fn, reps: int) -> float:
    mx.eval(fn())
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lengths", default="1024,4096,8192")
    ap.add_argument("--reps", type=int, default=15)
    a = ap.parse_args()
    from mlx_vlm.models.qwen3_5 import gated_delta as gd

    step = gd.gated_delta_kernel
    mx.random.seed(0)
    for t in (int(x) for x in a.lengths.split(",")):
        q = (mx.random.normal((1, t, 16, 128)) * 0.05).astype(mx.bfloat16)
        k = (mx.random.normal((1, t, 16, 128)) * 0.3).astype(mx.bfloat16)
        v = (mx.random.normal((1, t, 48, 128)) * 0.3).astype(mx.bfloat16)
        g = mx.sigmoid(mx.random.normal((1, t, 48)) + 2.0)
        beta = mx.sigmoid(mx.random.normal((1, t, 48))).astype(mx.bfloat16)
        state = mx.zeros((1, 48, 128, 128), dtype=mx.float32)
        mx.eval(q, k, v, g, beta, state)
        t_step = timed(lambda: step(q, k, v, g, beta, state, None), a.reps)
        t_fast = timed(
            lambda: mx.fast.gated_delta_update(q, k, v, g, beta, state, None), a.reps
        )
        print(
            f"T={t:6d} step {t_step:8.3f} ms  chunked {t_fast:8.3f} ms  step/chunked {t_step / t_fast:5.2f}x  difference per layer {t_step - t_fast:7.3f} ms (x48 layers {48 * (t_step - t_fast):8.1f} ms)",
            flush=True,
        )


if __name__ == "__main__":
    main()
