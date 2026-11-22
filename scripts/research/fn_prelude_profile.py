"""Where the host time goes between the start of a Flash-Next MTP round and the first GPU work it submits.

The GPU sits idle for ~2.6 ms per round in the graph segment (gpu_window); this times, per round (median over
many): step entry -> forward entry, ``_prepare`` (cache async_eval + transactions), forward entry -> first
``async_eval`` of the layer loop, that async_eval's own cost, and step entry -> first async_eval returned.
Plain timing (no profiler, no forced evals). Run through gpuq.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

TEXT = (
    "The lighthouse stood at the edge of the cliff, its white tower weathered by a hundred winters. "
    "Every evening the keeper climbed the spiral stairs, trimmed the wick, and watched the ships pass "
    "far below. In the morning he wrote the weather in a worn ledger. "
)


async def run(args) -> int:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.round_driver import driver as drv
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.types import EngineConfig
    from yunshu_engine.engine import Engine

    settings.set_override("YUNSHU_DRAFT", "mtp")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    pc = time.perf_counter
    S = {"on": False, "rows": [], "cur": None}
    ostep, ofwd, oprep, oae = (
        drv.RoundDriver._decode_step,
        fn.FlashNextBatch.forward,
        fn._prepare,
        mx.async_eval,
    )

    def step(self):
        if not S["on"]:
            return ostep(self)
        S["cur"] = {"t0": pc(), "first_ae": None}
        try:
            return ostep(self)
        finally:
            cur = S["cur"]
            S["cur"] = None
            if "fwd" in cur and cur["first_ae"] is not None:
                S["rows"].append(cur)

    def fwd(self, lens, tokens):
        cur = S["cur"]
        if cur is not None:
            cur["fwd"] = pc()
        return ofwd(self, lens, tokens)

    def prep(*a, **k):
        cur = S["cur"]
        t = pc()
        out = oprep(*a, **k)
        if cur is not None:
            cur["prep_ms"] = (pc() - t) * 1e3
            cur["prep_end"] = pc()
        return out

    def ae(*a, **k):
        cur = S["cur"]
        if (
            cur is None
            or "fwd" not in cur
            or cur["first_ae"] is not None
            or "prep_end" not in cur
        ):
            return oae(*a, **k)
        t = pc()
        out = oae(*a, **k)
        cur["first_ae"] = t
        cur["first_ae_ms"] = (pc() - t) * 1e3
        cur["first_ae_end"] = pc()
        return out

    (
        drv.RoundDriver._decode_step,
        fn.FlashNextBatch.forward,
        fn._prepare,
        mx.async_eval,
    ) = step, fwd, prep, ae
    tok = engine._processor.tokenizer
    prompt = tok.decode(tok.encode(TEXT * (args.ctx // 36 + 1))[: args.ctx])

    async def go(max_tokens, on_at):
        n = 0
        async for _ in engine.generate_stream(
            messages=[
                {"role": "user", "content": prompt + "\nContinue the story at length."}
            ],
            max_tokens=max_tokens,
            temperature=0,
            enable_thinking=False,
        ):
            n += 1
            if n == on_at:
                S["on"], S["rows"] = True, []
            if S["on"] and len(S["rows"]) >= 200:
                S["on"] = False

    await go(48, 0)
    await go(600, 60)
    rows = S["rows"]

    def med(f):
        return round(statistics.median(f(r) for r in rows), 3)

    out = {
        "ctx": args.ctx,
        "rounds": len(rows),
        "step_to_forward_ms": med(lambda r: (r["fwd"] - r["t0"]) * 1e3),
        "prepare_ms": med(lambda r: r["prep_ms"]),
        "forward_to_prepare_end_ms": med(lambda r: (r["prep_end"] - r["fwd"]) * 1e3),
        "prepare_end_to_first_async_eval_ms": med(
            lambda r: (r["first_ae"] - r["prep_end"]) * 1e3
        ),
        "first_async_eval_call_ms": med(lambda r: r["first_ae_ms"]),
        "step_entry_to_first_work_submitted_ms": med(
            lambda r: (r["first_ae_end"] - r["t0"]) * 1e3
        ),
    }
    args.out.write_text(json.dumps(out, indent=1))
    print(json.dumps(out), "complete")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
