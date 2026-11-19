"""One Flash-Next GDN layer, identical inputs: the step kernel vs mx.fast.gated_delta_update (chunked).

Captures the arguments ``(q, k, v, g, beta, state, mask)`` of the first N calls of ``gated_delta_kernel`` while a real prompt
prefills through the served model's own forward (step kernel, split mode off), then feeds the same tensors to
  step      the upstream kernel the capture wrapped,
  chunked   ``mx.fast.gated_delta_update`` (what ``gdn_prefill.chunked_padded`` calls after padding),
and prints shapes, dtypes, value ranges and the relative error of the outputs and of the final state.

usage: fn_gdn_wiring.py --model <dir> --text-file F [--tokens 512] [--layers 3]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "python"), str(Path(__file__).resolve().parent)]

import fn_split_bisect as fsb  # noqa: E402
import fn_split_vs_stock as fvs  # noqa: E402


def rel(a, b) -> float:
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.linalg.norm(a - b) / (mx.linalg.norm(b) + 1e-9)).item()


def describe(name, x) -> str:
    if x is None:
        return f"{name}=None"
    x32 = x.astype(mx.float32)
    return f"{name}{tuple(x.shape)} {x.dtype} [{x32.min().item():.3g}, {x32.max().item():.3g}]"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--text-file")
    ap.add_argument("--tokens", type=int, default=512)
    ap.add_argument("--layers", type=int, default=3)
    a = ap.parse_args()
    lm = fsb.load_served(a.model)
    from mlx_vlm.models.qwen3_5 import gated_delta as gd

    from yunshu_engine.kernels import gdn_prefill

    step = gd.gated_delta_kernel
    captured: list = []

    def capture(q, k, v, g, beta, state, mask=None):
        if len(captured) < a.layers:
            captured.append((q, k, v, g, beta, state, mask))
        return step(q, k, v, g, beta, state, mask)

    gd.gated_delta_kernel = capture
    ids = fvs.prompt_ids(a.model, a.tokens, a.text_file)
    with gdn_prefill.step_kernel():
        cache = lm.make_cache()
        lm(mx.array(ids, dtype=mx.int32)[None], cache=cache)
        mx.eval([c.state for c in cache if hasattr(c, "state")][:1])
    gd.gated_delta_kernel = step
    print("gdn_prefill installed:", gdn_prefill._STATE, flush=True)
    print(
        f"captured {len(captured)} GDN calls; step kernel = {step.__module__}.{step.__name__}",
        flush=True,
    )
    for i, (q, k, v, g, beta, state, mask) in enumerate(captured):
        print(
            f"call {i}:",
            describe("q", q),
            describe("k", k),
            describe("v", v),
            describe("g", g),
            describe("beta", beta),
            describe("state", state),
            "mask",
            None if mask is None else tuple(mask.shape),
            flush=True,
        )
        with (
            gdn_prefill.step_kernel()
        ):  # the wrapper's own bypass: the upstream step kernel, not the chunked entry
            y0, s0 = step(q, k, v, g, beta, state, mask)
        y1, s1 = mx.fast.gated_delta_update(q, k, v, g, beta, state, mask)
        yr, sr = gd.gated_delta_ops(
            q.astype(mx.float32),
            k.astype(mx.float32),
            v.astype(mx.float32),
            g,
            beta.astype(mx.float32),
            state,
            mask,
        )  # fp32 sequential ground truth
        mx.eval(yr, sr)
        print(
            f"  vs fp32 ops reference: step y {rel(y0, yr):.3e} state {rel(s0, sr):.3e} | chunked y {rel(y1, yr):.3e} state {rel(s1, sr):.3e}",
            flush=True,
        )
        y2, s2 = gdn_prefill.chunked_padded(q, k, v, g, beta, state, mask)
        mx.eval(y0, s0, y1, s1, y2, s2)
        print(
            f"  step vs fast: y rel {rel(y1, y0):.3e} state rel {rel(s1, s0):.3e}",
            flush=True,
        )
        print(
            f"  step vs chunked_padded: y rel {rel(y2, y0):.3e} state rel {rel(s2, s0):.3e}",
            flush=True,
        )
        # a per-chunk look: where along the sequence does the output start to differ
        rows = y0.shape[1]
        marks = [m for m in (1, 16, 64, 128, 256, rows) if m <= rows]
        print(
            "  y rel by prefix rows:",
            " ".join(f"{m}:{rel(y1[:, :m], y0[:, :m]):.2e}" for m in marks),
            flush=True,
        )


if __name__ == "__main__":
    main()
