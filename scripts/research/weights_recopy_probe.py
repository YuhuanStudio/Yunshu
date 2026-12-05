"""Does re-materializing every weight into fresh buffers change plain decode speed? (GPU; submit through gpuq.)

    python weights_recopy_probe.py --model DIR --out OUT.json [--tokens 300] [--reps 3]

Loads the checkpoint through ``Engine``, measures greedy single-row decode tok/s (``--reps`` streams of ``--tokens``), copies every parameter of the
language model into a new buffer (``copy_leaf``: the value plus zero, a real copy for floats and integers alike), drops the caches that keep the old
arrays (the fused-kernel plans), evaluates, and measures again. Order: ``--reps`` streams before, the copy, ``--reps`` after (run the job twice to see drift). Prints the median of each arm and the bound-buffer facts that matter (parameter count, bytes). Exits nonzero if a copy differs from its
original (checked on a sample) or a stream is shorter than asked.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

PROMPT = (
    "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests. "
    "Do not stop early."
)


def median(xs: list[float]) -> float:
    return statistics.median(xs)


def tree_leaves_count(tree) -> int:
    """Number of array leaves of a nested dict / list parameter tree."""
    if isinstance(tree, dict):
        return sum(tree_leaves_count(v) for v in tree.values())
    if isinstance(tree, (list, tuple)):
        return sum(tree_leaves_count(v) for v in tree)
    return 1


async def run(args) -> int:
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", "off")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    lm = engine._model.language_model

    async def decode_rate() -> float:
        first = last = None
        n = 0
        async for _ in engine.generate_stream(
            messages=[{"role": "user", "content": PROMPT}],
            max_tokens=args.tokens,
            temperature=0,
            enable_thinking=False,
        ):
            n += 1
            now = time.perf_counter()
            first = first or now
            last = now
        if n < args.tokens * 0.9:
            raise RuntimeError(f"stream ended after {n} of {args.tokens} tokens")
        return (n - 1) / (last - first)

    def copy_leaf(a):
        if not isinstance(a, mx.array):
            return a
        return (a | 0) if a.dtype in (mx.uint32, mx.int32, mx.uint8) else a + 0

    def recopy() -> dict:
        params = lm.parameters()
        old = [a for _, a in tree_flatten(params)]
        new_params = tree_map(copy_leaf, params)
        mx.eval(new_params)
        lm.update(new_params)
        # the fused-kernel plans keep the arrays they were built on: rebuild them from the new ones
        from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as tfh

        tfh._STATE["modules"].clear()
        mx.clear_cache()
        flat = [a for _, a in tree_flatten(new_params)]
        for a, b in list(zip(old, flat, strict=True))[:: max(1, len(old) // 50)]:
            if a.shape != b.shape or not bool(mx.array_equal(a, b)):
                raise RuntimeError("a copied weight differs from its original")
        return {"parameters": len(flat), "bytes": int(sum(x.nbytes for x in flat))}

    await decode_rate()  # warm up
    arms: dict[str, list[float]] = {"before": [], "after": []}
    for _ in range(args.reps):
        arms["before"].append(await decode_rate())
    info = recopy()
    await decode_rate()  # the plans are rebuilt on the new arrays
    for _ in range(args.reps):
        arms["after"].append(await decode_rate())
    print(json.dumps(arms), flush=True)
    out = {
        "arms": arms,
        "median": {k: median(v) for k, v in arms.items()},
        "recopy": info,
    }
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out["median"]), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tokens", type=int, default=300)
    ap.add_argument("--reps", type=int, default=3)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
