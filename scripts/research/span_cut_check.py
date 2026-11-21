"""K-1 (J-2 step 2): does the batch-invariant span forward give the same prompt output whatever the span cuts?

The same prompt of a served Flash-Next checkpoint is prefilled (a) as one span and (b) cut at each of --cuts, through
the batch-invariant forward (the decode / verify arithmetic) and, as the baseline, through the model's own prefill call.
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
    ap.add_argument(
        "--lane",
        action="store_true",
        help="with --serving: also convert the dense projections to lane linears (off by default)",
    )
    ap.add_argument(
        "--serving",
        action="store_true",
        help="configure the model as serving does (needs YUNSHU_QWEN4_LANE=1 in the environment): lane projections, "
        "NAX prefill, split-invariant prefill; the model_call path then runs each span in its prefill scope",
    )
    a = ap.parse_args()
    import mlx.core as mx

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from fn_split_bisect import load_served, state_arrays

    from yunshu_engine.arch.qwen4 import flashnext
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    lm = load_served(a.model)
    if a.serving:
        from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks

        from yunshu_engine.arch.qwen4.mtp import lane_projections

        # configure_serving's two steps without its decode-head requirement (the tiny research model has none)
        kernels = lane_projections(lm, head=False) if a.lane else {}
        kernels["split_prefill"] = Qwen4Hooks().install_split_prefill(lm)
        print(f"serving kernels: {kernels}", flush=True)
    ql = qwen4_first_module("language")

    def span_forward(lm, inputs, cache):
        """A span on the batch-invariant forward (the decode / verify arithmetic): the HC state rows [T, W]."""
        mx.async_eval([entry.state for entry in cache])
        offset = int(cache[lm.model.fa_idx].offset)
        positions = (offset + mx.arange(inputs.shape[1], dtype=mx.int64))[None]
        out = ql._QWEN4_BATCH_INVARIANT_FORWARD(
            lm, inputs, cache=cache, position_ids=positions, skip_logits=True
        )
        return out.hidden_states[-1][0]

    ids = [(7 * i + 3) % 200 + 5 for i in range(a.n)]

    def run(path: str, ends: list[int]):
        cache = lm.make_cache()
        outs, start = [], 0
        for end in ends:
            inputs = mx.array(ids[start:end], dtype=mx.int32)[None]
            if path == "span_forward":
                h = span_forward(lm, inputs, cache)
            else:
                with flashnext._span_scope(end - start):
                    h = lm(
                        inputs, cache=cache, return_hidden=True, skip_logits=True
                    ).hidden_states[0][0]
            mx.eval(h)
            outs.append(h.astype(mx.float32))
            start = end
        mx.eval([s for _, s in state_arrays(cache)])
        return mx.concatenate(outs, axis=0), state_arrays(cache)

    from yunshu_engine.arch.qwen4 import dflash as qwen4_dflash

    layer_ids = list(range(len(lm.model.layers)))
    kinds = ["GDN" if layer.is_linear else "QSA" for layer in lm.model.layers]

    def run_layers(ends: list[int]):
        """Each layer's committed stream mean for every position, through the fused forward's capture."""
        cache = lm.make_cache()
        per_layer: list[list] = [[] for _ in layer_ids]
        start = 0
        for end in ends:
            inputs = mx.array(ids[start:end], dtype=mx.int32)[None]
            out, hidden = qwen4_dflash.capture_forward(
                lm, inputs, cache, layer_ids, skip_logits=True
            )
            mx.eval(hidden, *out.hidden_states)
            for i, x in enumerate(out.hidden_states):
                per_layer[i].append(x[0].astype(mx.float32))
            start = end
        return [mx.concatenate(rows, axis=0) for rows in per_layer]

    base_layers = run_layers(spans_for(a.n, None, a.chunk))
    for cut in [int(c) for c in a.cuts.split(",") if c.isdigit()]:
        got = run_layers(spans_for(a.n, cut, a.chunk))
        first = None
        for i, (x, y) in enumerate(zip(got, base_layers, strict=True)):
            differ = (x != y).reshape(x.shape[0], -1).any(axis=1)
            n_diff = int(differ.sum().item())
            if n_diff and first is None:
                first_row = int(mx.argmax(differ.astype(mx.int32)).item())
                first = (i, kinds[i], n_diff, first_row)
        print(
            f"layer_capture cut {cut:<6d} first differing layer "
            + (
                f"L{first[0]} ({first[1]}) rows {first[2]}/{a.n} from row {first[3]}"
                if first
                else "none"
            ),
            flush=True,
        )

    bad = 0
    for path in ("model_call", "span_forward"):
        # the baseline is the prompt cut into --chunk pieces (the aligned plan's smallest run); the other plans
        # cut at ``--cuts`` (extra ends) or merge pieces into longer runs (``run:N`` = N-row pieces)
        base_h, base_state = run(path, spans_for(a.n, None, a.chunk))
        for cut in [c for c in a.cuts.split(",")]:
            if cut.startswith("run:"):
                ends = spans_for(a.n, None, int(cut[4:]))
            else:
                ends = spans_for(a.n, int(cut), a.chunk)
            h, state = run(path, ends)
            rows = int(((h != base_h).reshape(h.shape[0], -1).any(axis=1)).sum().item())
            worst = float(mx.abs(h - base_h).max().item())
            cache_worst = max(
                float(mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max().item())
                for (_, x), (_, y) in zip(state, base_state, strict=True)
            )
            print(
                f"{path:13s} cut {cut:<6s} HC rows differing {rows}/{a.n} max|d| {worst:.3e}  cache max|d| {cache_worst:.3e}",
                flush=True,
            )
            if path == "span_forward" and (rows or cache_worst):
                bad += 1
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
