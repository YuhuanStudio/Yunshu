"""Effective memory bandwidth of the Inkling-2-Mini attention projections at one decode row, in a chained (unsynchronised) run of every layer's own weights.

    inkling2_proj_bench.py --model DIR                (gpuq only)

For each projection name: the layers' real weights, one token row, all layers chained in one eval (the pipelined-step regime), the time per call and
the bytes read per call over it. Then the same names fused into one matrix per layer (concatenated rows) for the lossless-fusion estimate."""

from __future__ import annotations

import argparse
import os
import sys
import time

NAMES = ("q_proj", "k_proj", "v_proj", "r_proj", "gate_proj", "sink_proj", "o_proj")


def main() -> int:
    import mlx.core as mx
    from mlx_vlm import load

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    model, _ = load(os.path.expandvars(a.model))
    layers = model.language_model.model.layers
    attns = [layer.self_attn for layer in layers]

    def timed(fn):
        mx.eval(fn())
        best = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            mx.eval(fn())
            best.append(time.perf_counter() - t0)
        return sorted(best)[len(best) // 2]

    tot_t = tot_b = 0.0
    for name in NAMES:
        projs = [getattr(at, name) for at in attns]
        w0 = projs[0].weight
        nbytes = sum(
            sum(v.nbytes for v in p.parameters().values() if hasattr(v, "nbytes"))
            if hasattr(p, "parameters")
            else 0
            for p in projs
        )
        width = w0.shape[-1] if type(projs[0]).__name__ == "Linear" else None
        xs = mx.ones((1, 1, width or 2304), mx.bfloat16)

        def chain(projs=projs, xs=xs, at=attns):
            return [a_._project(p, xs) for a_, p in zip(at, projs)]

        t = timed(chain)
        tot_t += t
        tot_b += nbytes
        print(
            f"PROJ {name}: {type(projs[0]).__name__} w{tuple(w0.shape)} {w0.dtype}; {t / len(projs) * 1e6:.0f} us per call, {nbytes / len(projs) / 1e6:.1f} MB per call, {nbytes / t / 1e9:.0f} GB/s",
            flush=True,
        )
    print(
        f"PROJ all seven (24 layers): {tot_t * 1e3:.2f} ms, {tot_b / 1e9:.2f} GB, {tot_b / tot_t / 1e9:.0f} GB/s; x2 for 48 applications of 24..",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
