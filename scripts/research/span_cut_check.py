"""K-1 (J-2 step 2): does the batch-invariant span forward give the same prompt output whatever the span cuts?

The same prompt of a served Flash-Next checkpoint is prefilled (a) as one span and (b) cut at each of --cuts, through
`flashnext.span_forward` (the decode/verify arithmetic) and, as the baseline, through the model's own prefill call.
The HC states of every position and the final cache arrays are bit-compared against the one-span run of the same path.
Prints one line per (path, cut); exit 1 when a span_forward cut differs, so a failed job is a finding.

usage: span_cut_check.py --model <checkpoint dir> [--n 96] [--cuts 16,32,65] [--chunk 8]
"""

from __future__ import annotations

import argparse
import sys


def spans_for(n: int, cut: int | None, chunk: int) -> list[int]:
    """Span ends covering n tokens: chunk-sized pieces, with an extra end at ``cut`` when given."""
    ends = list(range(chunk, n, chunk)) + [n]
    if cut is not None and 0 < cut < n and cut not in ends:
        ends = sorted(set(ends + [cut]))
    return ends


def max_abs(a, b) -> float:
    import numpy as np

    return float(
        np.abs(np.asarray(a, dtype="float32") - np.asarray(b, dtype="float32")).max()
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=96)
    ap.add_argument("--cuts", default="16,32,65")
    ap.add_argument("--chunk", type=int, default=8)
    a = ap.parse_args()
    import mlx.core as mx

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from fn_split_bisect import load_served, state_arrays

    from yunshu_engine.arch.qwen4 import flashnext

    lm = load_served(a.model)
    ids = [(7 * i + 3) % 200 + 5 for i in range(a.n)]

    def run(path: str, ends: list[int]):
        cache = lm.make_cache()
        outs, start = [], 0
        for end in ends:
            inputs = mx.array(ids[start:end], dtype=mx.int32)[None]
            if path == "span_forward":
                h = flashnext.span_forward(lm, inputs, cache)[0]
            else:
                h = lm(
                    inputs, cache=cache, return_hidden=True, skip_logits=True
                ).hidden_states[0][0]
            mx.eval(h)
            outs.append(h.astype(mx.float32))
            start = end
        mx.eval([s for _, s in state_arrays(cache)])
        return mx.concatenate(outs, axis=0), state_arrays(cache)

    bad = 0
    for path in ("model_call", "span_forward"):
        base_h, base_state = run(path, [a.n])
        for cut in [int(c) for c in a.cuts.split(",")]:
            h, state = run(path, spans_for(a.n, cut, a.chunk))
            rows = int(((h != base_h).reshape(h.shape[0], -1).any(axis=1)).sum().item())
            worst = float(mx.abs(h - base_h).max().item())
            cache_worst = max(
                float(mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max().item())
                for (_, x), (_, y) in zip(state, base_state, strict=True)
            )
            print(
                f"{path:13s} cut {cut:<4d} HC rows differing {rows}/{a.n} max|d| {worst:.3e}  cache max|d| {cache_worst:.3e}",
                flush=True,
            )
            if path == "span_forward" and (rows or cache_worst):
                bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
