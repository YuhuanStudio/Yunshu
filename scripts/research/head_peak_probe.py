"""Peak-memory cost of the vocabulary head ops on a loaded model (which op leaves the multi-GiB freed pool after a drafted decode).

Runs INSIDE a gpuq job:  head_peak_probe.py MODEL
For R rows of hidden: embed.as_linear (tied head), argmax of it, the same row by row; prints the transient (peak - active) in MiB.
"""

from __future__ import annotations

import json
import sys

import mlx.core as mx


def transient(fn) -> float:
    mx.clear_cache()
    mx.eval(mx.zeros(1))
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    out = fn()
    mx.eval(out)
    peak = mx.get_peak_memory()
    del out
    return round((peak - base) / (1 << 20), 1)


def main(argv: list[str]) -> int:
    from mlx_vlm import load

    model, _ = load(argv[0])
    lm = model.language_model
    emb = lm.model.embed_tokens
    head = getattr(lm, "lm_head", None)
    print(
        "head",
        type(head).__name__,
        "embed",
        type(emb).__name__,
        emb.weight.dtype,
        emb.weight.shape,
        flush=True,
    )
    d = int(emb.weight.shape[1])
    res = {}
    for rows in (1, 2, 8, 32):
        x = mx.random.normal((rows, d)).astype(mx.bfloat16)
        mx.eval(x)
        f = head if head is not None else emb.as_linear
        res[f"head_r{rows}"] = transient(lambda: f(x))
        res[f"argmax_r{rows}"] = transient(lambda: mx.argmax(f(x), axis=-1))
        res[f"rowwise_r{rows}"] = transient(
            lambda: mx.concatenate([f(x[r : r + 1]) for r in range(rows)])
        )
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
