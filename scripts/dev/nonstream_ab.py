#!/usr/bin/env python3
"""Non-streaming A/B: engine.generate (direct consumer) vs a fold of engine.generate_stream.

    nonstream_ab.py --model DIR [--reps 7] [--max-tokens 64] [--text-mode]

Same prompt and greedy params on one loaded engine, interleaved (A B A B ...). Reports median wall time per call and
decode-equivalent tokens/s for each, and whether the folded text equals the direct text. Run through gpuq.
Decision rule (ARCH output module): the fold replaces engine.generate only if it is not slower beyond noise.
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time


async def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--text-mode", action="store_true")
    a = ap.parse_args()
    from yunshu_engine.engine import Engine

    eng = Engine(a.model, text_mode=a.text_mode)
    await eng.start()
    msgs = [
        {"role": "user", "content": "Write a short story about a lighthouse keeper."}
    ]
    kw = dict(max_tokens=a.max_tokens, temperature=0.0, seed=1)

    async def direct():
        t = time.perf_counter()
        r = await eng.generate(messages=msgs, **kw)
        # generate() wraps reasoning in think tags; the fold joins the raw pieces
        txt = r["text"].replace("<think>", "").replace("</think>", "")
        return time.perf_counter() - t, txt, r.get("completion_tokens", 0)

    async def fold():
        t = time.perf_counter()
        text, n, ttft = [], 0, None
        async for o in eng.generate_stream(messages=msgs, **kw):
            if o.new_text:
                ttft = ttft or time.perf_counter() - t
                text.append(
                    o.new_text
                )  # reasoning and answer, as generate() joins them
            n = max(n, o.completion_tokens or 0)
        return time.perf_counter() - t, "".join(text), n

    await direct()
    await fold()  # warm both
    d, f, texts = [], [], set()
    for _ in range(a.reps):
        r = await direct()
        d.append(r)
        texts.add(("direct", r[1]))
        r = await fold()
        f.append(r)
        texts.add(("fold", r[1]))
    for name, rs in (("direct", d), ("fold", f)):
        wall = statistics.median(x[0] for x in rs)
        toks = statistics.median(x[2] for x in rs)
        print(
            f"{name:6s} median {wall * 1000:.1f} ms  tokens {toks}  {toks / wall:.1f} tok/s  (all: {[round(x[0] * 1000) for x in rs]})"
        )
    same = len({t for k, t in texts}) == 1
    print("texts equal:", same)
    print("RESULT", "PASS" if same else "FAIL", "complete")
    await eng.stop()
    return 0 if same else 1


raise SystemExit(asyncio.run(main()))
