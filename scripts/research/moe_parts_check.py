"""P-1 fix B: which part of a Flash-Next MoE block still depends on the row count under the split prefill chain?

Loads a served checkpoint, engages the split prefill chain (`Qwen4Hooks.install_split_prefill`), and runs one MoE layer's
parts inside the prefill scope on the same rows packed at two run lengths (--short, --long). For each part it prints how
many of the shared rows differ bit-for-bit. Exit 1 when any part differs.

usage: moe_parts_check.py --model DIR [--layer 0] [--short 1984] [--long 2048]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def differing_rows(a, b) -> int:
    """Rows that differ bit-for-bit between two [R, ...] float arrays of equal shape."""
    import numpy as np

    a = np.asarray(a, dtype="float32")
    b = np.asarray(b, dtype="float32")
    return int((a != b).reshape(a.shape[0], -1).any(axis=1).sum())


def summarize(counts: dict[str, int]) -> list[str]:
    return [
        f"{name:14s} {'bit-equal' if n == 0 else f'DIFFERS in {n} rows'}"
        for name, n in counts.items()
    ]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--layer", type=int, default=0)
    ap.add_argument(
        "--short",
        default="64,100,896,960,1984",
        help="comma list of run lengths compared with --long",
    )
    ap.add_argument(
        "--scale",
        type=float,
        default=1.0,
        help="multiplier of the unit-variance inputs; row 0 channel 0 gets an outlier",
    )
    ap.add_argument("--long", type=int, default=2048)
    a = ap.parse_args()
    import mlx.core as mx
    from fn_split_bisect import load_served
    from moe_rows_check import make_inputs

    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks
    from yunshu_engine.kernels import gdn_prefill

    lm = load_served(a.model)
    print("engage", Qwen4Hooks().install_split_prefill(lm), flush=True)
    mlp = lm.model.layers[a.layer].mlp
    print("gate type", type(mlp.gate).__name__, flush=True)
    dim = int(lm.model.args.hidden_size)
    x = (mx.array(make_inputs(a.long, dim)) * (2 * a.scale)).astype(mx.bfloat16)
    x = x * (
        1.0 + 30.0 * (mx.arange(dim) % 97 == 0).astype(mx.bfloat16)
    )  # a few outlier channels like real hidden states

    def parts(block):
        gates = mlp.gate(block)
        sm = mx.softmax(gates, axis=-1, precise=True)
        k = mlp.top_k
        inds = mx.argpartition(sm, kth=-k, axis=-1)[..., -k:]
        scores = mx.take_along_axis(sm, inds, axis=-1)
        scores = scores / scores.sum(axis=-1, keepdims=True)
        routed = mlp.switch_mlp(block, inds)
        shared = mlp.shared_expert(block)
        sgate = mlp._shared_expert_scale(block)
        full = mlp(block)
        return {
            "gate": gates,
            "scores": scores,
            "inds": mx.sort(inds, axis=-1),
            "routed": routed,
            "shared": shared,
            "shared_gate": sgate,
            "block": full,
        }

    bad = 0
    with gdn_prefill.prefill_scope(True):
        long_ = parts(x[None, : a.long])
        for n in (int(v) for v in a.short.split(",")):
            short = parts(x[None, :n])
            counts = {}
            for name in long_:
                lo = long_[name][0][:n].astype(mx.float32)
                sh = short[name][0].astype(mx.float32)
                mx.eval(lo, sh)
                counts[name] = differing_rows(lo, sh)
            print(f"-- {n} rows vs {a.long}", flush=True)
            for line in summarize(counts):
                print(line, flush=True)
            bad += sum(counts.values())
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
