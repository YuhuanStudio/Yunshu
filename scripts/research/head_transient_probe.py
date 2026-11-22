"""Peak memory above the active bytes of the vocabulary-head projection on a float (bf16) model.

Usage: head_transient_probe.py MODEL_DIR [--rows 1 2 8 16]. Prints one JSON line per variant: the head applied as the
serving path does (one ``as_linear`` call per row, concatenated), as one batched call, and in float32. Exits nonzero
when the model has no float tied head (nothing to measure).
"""

from __future__ import annotations

import argparse
import json
import sys

import mlx.core as mx
import mlx.nn as nn


def peak_growth(fn) -> int:
    """Bytes the peak rises above the active memory before ``fn`` ran (its result is evaluated, then dropped)."""
    mx.eval()
    mx.clear_cache()
    base = mx.get_active_memory()
    mx.reset_peak_memory()
    out = fn()
    mx.eval(out)
    grown = mx.get_peak_memory() - base
    del out
    return int(grown)


def variants(embed: nn.Embedding, x: mx.array) -> dict:
    rows = int(x.shape[0])
    return {
        "per_row_concat": lambda: mx.concatenate(
            [embed.as_linear(x[r : r + 1]) for r in range(rows)]
        ),
        "batched": lambda: embed.as_linear(x),
        "batched_f32_in": lambda: embed.as_linear(x.astype(mx.float32)),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 2, 8, 16])
    a = ap.parse_args(argv)
    from mlx_vlm.utils import load

    model, _ = load(a.model)
    lm = getattr(model, "language_model", model)
    body = getattr(lm, "model", lm)
    embed = body.embed_tokens
    if getattr(lm, "lm_head", None) is not None or isinstance(
        embed, nn.QuantizedEmbedding
    ):
        print(json.dumps({"error": "no float tied head"}))
        return 1
    hidden = int(embed.weight.shape[1])
    print(
        json.dumps(
            {"head_bytes": int(embed.weight.nbytes), "dtype": str(embed.weight.dtype)}
        ),
        flush=True,
    )
    for rows in a.rows:
        x = mx.random.normal((rows, hidden)).astype(embed.weight.dtype)
        mx.eval(x)
        for name, fn in variants(embed, x).items():
            peak_growth(fn)  # warm up the kernel cache
            print(
                json.dumps(
                    {"rows": rows, "variant": name, "peak_growth": peak_growth(fn)}
                ),
                flush=True,
            )
    return 0


if __name__ == "__main__":
    sys.exit(main())
