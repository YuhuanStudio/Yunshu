"""K-1: where does the fused prefill loop lose time against the upstream layers at large row counts?

For one MoE layer of a served Flash-Next checkpoint and R in --rows, times (median of --reps evaluated calls):
  moe_upstream   mlp(x)                         the upstream sparse-MoE block (prefill today)
  moe_router     fused router (16-row pieces)
  moe_experts    fused gate/up + picks + down (tf_hc_forward._grouped, given the logits)
  hc_upstream    attn_hyper_connection(stream)  the upstream HC module
  hc_fused       hc_norm + hc_project           the fused HC pair (no write-back)
Prints one line per (op, R) in ms and the fused/upstream ratios. Timing is per op with an eval each, so a
small op's launch cost is included (it is how the loop runs).

usage: prefill_module_timing.py --model <checkpoint dir> [--rows 512,2048,8192] [--reps 5]
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time


def median_ms(fn, reps: int) -> float:
    """Median wall time of ``fn()`` in milliseconds over ``reps`` calls (after one warm-up call)."""
    fn()
    samples = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(samples)


def ratio(fused: float, upstream: float) -> float:
    return fused / upstream if upstream else float("inf")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="512,2048,8192")
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    import mlx.core as mx

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from fn_split_bisect import load_served

    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as tfh
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import hc as tf_hc

    lm = load_served(a.model)
    layer = next(
        lyr
        for lyr in lm.model.layers
        if hasattr(getattr(lyr, "mlp", None), "switch_mlp")
    )
    mlp = layer.mlp
    plan = tfh._moe_plan(mlp)
    if plan is None:
        raise SystemExit("the MoE layer has no fused plan (not eligible)")
    dim = int(lm.model.args.hidden_size)
    streams = int(lm.model.args.hc_count)
    hc_plan = tfh._plan(layer.attn_hyper_connection)
    rows = [int(r) for r in a.rows.split(",")]
    import numpy as np

    rng = np.random.default_rng(3)
    for r in rows:
        x = mx.array((rng.standard_normal((r, dim)) * 0.5).astype("float32")).astype(
            mx.bfloat16
        )
        h = mx.array(
            (rng.standard_normal((r, dim * streams)) * 0.5).astype("float32")
        ).astype(mx.bfloat16)
        mx.eval(x, h)

        def moe_up():
            mx.eval(mlp(x[None]))

        def router():
            mx.eval(experts.router(x, plan["router"]))

        logits = experts.router(x, plan["router"])
        mx.eval(logits)

        def exp():
            y, w, _ = tfh._grouped(
                experts, plan, plan["sw"], plan["se"], x, logits, None
            )
            mx.eval(y, w)

        def hc_up():
            mx.eval(layer.attn_hyper_connection(h[None])[0])

        def hc_fused():
            hn, ssp = tf_hc.hc_norm(h, streams=streams, write_back="none")
            mixed, inject = tf_hc.hc_project(
                hn,
                ssp,
                hc_plan["down"],
                hc_plan["up"],
                hc_plan["scale"],
                eps=hc_plan["eps"],
                streams=hc_plan["streams"],
                low=hc_plan["low"],
            )
            mx.eval(mixed, inject)

        t = {
            "moe_upstream": median_ms(moe_up, a.reps),
            "moe_router": median_ms(router, a.reps),
            "moe_experts": median_ms(exp, a.reps),
            "hc_upstream": median_ms(hc_up, a.reps),
            "hc_fused": median_ms(hc_fused, a.reps),
        }
        for name, ms in t.items():
            print(f"{name:13s} R={r:<6d} {ms:9.3f} ms", flush=True)
        moe_fused = t["moe_router"] + t["moe_experts"]
        print(
            f"ratio R={r:<6d} moe fused/upstream {ratio(moe_fused, t['moe_upstream']):.2f}  "
            f"hc fused/upstream {ratio(t['hc_fused'], t['hc_upstream']):.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
