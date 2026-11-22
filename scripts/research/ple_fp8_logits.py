"""Logits of a tiny Flash-Next checkpoint on a fixed prompt, loaded through the engine's own loader (hooks, sanitize,
PLE handling), for comparing the n-gram (PLE) table layouts (bf16 reference vs FP8 shard_N + weight_scale).

    python scripts/research/ple_fp8_logits.py --model /Volumes/Micron/models/tiny/flashnext_pleq8 --out ple_fp8.npz

Runs MLX: go through gpuq (scripts/dev/gpuq run -- ...). Writes the last-position logits for every prompt to ``--out``
(an .npz with float32 arrays) and prints the PLE table's loaded dtype and scale, so the run shows which layout was read.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault(
    "YUNSHU_PLE_STORAGE", "memory"
)  # the bf16 and FP8 tables are compared in RAM (external reads are a separate path)

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "python")]

# fixed token-id prompts (no tokenizer needed): a short one and a longer one that repeats n-grams
PROMPTS = [
    list(range(1000, 1024)),
    [5, 17, 42, 99, 17, 42, 99, 5, 17, 42, 99, 7, 8, 9, 10, 11, 5, 17, 42, 99],
]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    from yunshu_engine.engine import Engine

    eng = Engine.__new__(Engine)
    model = eng._load_vision_model(str(a.model))
    lm = getattr(model, "language_model", model)
    table = lm.model.layers[1].ple.ple_embedding.ngram_embedding
    shard = table.shards[0] if hasattr(table, "shards") else None
    weight = shard.weight if shard is not None else None
    print(
        f"PLE table: {type(table).__name__} shard0 dtype={getattr(weight, 'dtype', None)} "
        f"table_scale={getattr(table, 'table_scale', None)} scaled_class={'Scaled' in type(table).__name__}",
        flush=True,
    )
    out = {}
    for i, ids in enumerate(PROMPTS):
        logits = lm(mx.array([ids]), cache=lm.make_cache()).logits
        mx.eval(logits)
        out[f"p{i}"] = np.asarray(logits[0, -1].astype(mx.float32))
    np.savez(a.out, **out)
    for k, v in out.items():
        print(
            f"{k}: shape={v.shape} max|logit|={float(np.abs(v).max()):.4f} argmax={int(v.argmax())}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
