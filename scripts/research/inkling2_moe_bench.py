"""Effective memory bandwidth of the Inkling-2-Mini MoE pieces at one decode row, every layer's own weights chained in one eval (the pipelined-step regime).

    inkling2_moe_bench.py --model DIR                (gpuq only)

Per layer: the routing (`_route`), the expert projections (`switch_mlp`, top-k random experts) and the whole `SparseMoE` call; reported per call with the
bytes the selected experts read (weights + scales) over the time. Layers 0-19 are NVFP4 experts and 20-23 MXFP8: both are summed per group."""

from __future__ import annotations

import argparse
import os
import sys
import time


def main() -> int:
    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.models.inkling2 import language as L

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--reps", type=int, default=10)
    a = ap.parse_args()
    model, _ = load(os.path.expandvars(a.model))
    layers = [layer for layer in model.language_model.model.layers]
    moes = [layer.mlp for layer in layers]
    width = model.language_model.config.hidden_size
    x = mx.random.normal((1, 1, width)).astype(mx.bfloat16)

    def timed(fn):
        mx.eval(fn())
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            mx.eval(fn())
            ts.append(time.perf_counter() - t0)
        return sorted(ts)[len(ts) // 2]

    def expert_bytes(m):
        sw = m.switch_mlp
        total = 0
        for proj in (sw.gate_proj, sw.up_proj, sw.down_proj):
            n = proj.weight.shape[0]
            for v in proj.parameters().values():
                if hasattr(v, "nbytes"):
                    total += v.nbytes / n * m.top_k
        return total

    groups = {"nvfp4 0-19": range(0, 20), "mxfp8 20-23": range(20, 24)}
    for gname, idx in groups.items():
        ms = [moes[i] for i in idx]
        k = ms[0].top_k
        inds = [
            mx.array(
                [[[(7 * i + 13 * j) % ms[0].gate_weight.shape[0] for j in range(k)]]],
                dtype=mx.uint32,
            )
            for i in range(len(ms))
        ]

        def route(ms=ms):
            return [
                L._route(
                    x, m.gate_weight, m.e_score_correction_bias, m.top_k, m.route_scale
                )
                for m in ms
            ]

        def experts(ms=ms, inds=inds):
            return [m.switch_mlp(x, i) for m, i in zip(ms, inds, strict=True)]

        def whole(ms=ms):
            return [m(x) for m in ms]

        by = sum(expert_bytes(m) for m in ms)
        for name, fn in (
            ("route", route),
            ("switch_mlp", experts),
            ("SparseMoE", whole),
        ):
            t = timed(fn)
            extra = (
                f", {by / t / 1e9:.0f} GB/s over {by / len(ms) / 1e6:.1f} MB per call"
                if name != "route"
                else ""
            )
            print(
                f"MOE {gname} {name}: {t / len(ms) * 1e6:.0f} us per call{extra}",
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
