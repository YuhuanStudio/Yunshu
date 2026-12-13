"""Why the Qwen4 oMLX routed-MoE decode kernel declines on Flash-Next: one line per MoE block shape (class, training, top_k,
switch_mlp class, projection classes, bits / group) and the first decline reason of ``_build_plan`` per group. Run under gpuq
(loads the model: ``python scripts/research/fn_moe_probe.py MODEL``)."""

from __future__ import annotations

import asyncio
import collections
import sys


def describe(block) -> tuple:
    """A hashable summary of one MoE block (works on fakes: only ``get`` / attributes are read)."""
    sw = block.get("switch_mlp")
    attr = getattr(block, "switch_mlp", None)
    gp = sw.get("gate_proj") if sw is not None and hasattr(sw, "get") else None
    return (
        type(block).__name__,
        bool(getattr(block, "training", False)),
        getattr(block, "top_k", None),
        type(sw).__name__ if sw is not None else None,
        type(attr).__name__
        if attr is not None
        else None,  # set as a plain attribute but not in the module dict?
        type(gp).__name__ if gp is not None else None,
        (
            getattr(gp, "bits", None),
            getattr(gp, "group_size", None),
            getattr(gp, "mode", None),
        ),
    )


def summarize(blocks, build_plan) -> collections.Counter:
    out: collections.Counter = collections.Counter()
    for block in blocks:
        plan = build_plan(block)
        out[(*describe(block), "plan" if plan is not None else "declined")] += 1
    return out


async def main(path: str) -> None:
    from yunshu_engine.arch.qwen4.kernels import omlx_decode
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    eng = Engine(path, EngineConfig(prefill_step_size=512))
    await eng.start()
    try:
        lm = eng._model.language_model
        blocks = [
            m
            for _, m in lm.named_modules()
            if type(m).__name__.endswith("SparseMoeBlock")
        ]
        print("moe blocks", len(blocks), flush=True)
        for key, n in summarize(blocks, omlx_decode._build_plan).items():
            print(n, key, flush=True)
        print("children of block 0:", list(blocks[0].keys()), flush=True)
    finally:
        await eng.stop()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
