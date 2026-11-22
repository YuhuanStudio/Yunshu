"""Which GDN prefill is closer to an fp32 sequential truth: MLX main's chunked kernel or the per-token step kernel.

Same bf16 inputs for all three; truth runs the ops loop in fp32. Prints rel L2 error of the output and the final state.
Exit nonzero when a value is not finite."""

from __future__ import annotations

import json
import sys


def rel(a, b):
    import mlx.core as mx

    a = a.astype(mx.float32)
    b = b.astype(mx.float32)
    return float(
        (mx.linalg.norm((a - b).reshape(-1)) / mx.linalg.norm(b.reshape(-1))).item()
    )


def run(T: int, seed: int) -> dict:
    import mlx.core as mx
    from mlx_lm.models import gated_delta as gd
    from mlx_vlm.models.qwen3_5 import gated_delta as gv

    mx.random.seed(seed)
    B, Hk, Hv, D = 1, 16, 48, 128
    q = mx.random.normal((B, T, Hk, D))
    k = mx.random.normal((B, T, Hk, D))
    q = (q / mx.linalg.norm(q, axis=-1, keepdims=True) * D**-0.5).astype(mx.bfloat16)
    k = (k / mx.linalg.norm(k, axis=-1, keepdims=True)).astype(mx.bfloat16)
    v = mx.random.normal((B, T, Hv, D)).astype(mx.bfloat16)
    a_log = mx.random.uniform(shape=(Hv,), low=0.0, high=2.0)
    a = mx.random.normal((B, T, Hv))
    dt_bias = mx.random.normal((Hv,)) * 0.5
    g = gd.compute_g(a_log, a, dt_bias).astype(mx.float32)
    beta = mx.sigmoid(mx.random.normal((B, T, Hv))).astype(mx.bfloat16)
    s0 = mx.zeros((B, Hv, D, D), dtype=mx.float32)
    f32 = lambda x: x.astype(mx.float32)
    truth = gd.gated_delta_ops(f32(q), f32(k), f32(v), g, f32(beta), s0)
    chunk = mx.fast.gated_delta_update(q, k, v, g, beta, s0, None)
    step = gv.gated_delta_kernel(q, k, v, g, beta, s0)
    mx.eval(truth, chunk, step)
    out = {
        "T": T,
        "chunked_out": rel(chunk[0], truth[0]),
        "chunked_state": rel(chunk[1], truth[1]),
        "step_out": rel(step[0], truth[0]),
        "step_state": rel(step[1], truth[1]),
        "chunked_vs_step_out": rel(chunk[0], step[0]),
    }
    if not all(v == v and abs(v) != float("inf") for k_, v in out.items() if k_ != "T"):
        raise SystemExit(f"non-finite: {out}")
    return out


if __name__ == "__main__":
    for t in (512, 4096, 16384):
        print(json.dumps(run(t, 0)), flush=True)
    sys.exit(0)
