"""Needle recall of a served Qwen3.5-family model under YUNSHU_YARN_FACTOR, past the checkpoint's native window.

One engine (factor from --factor), several prompts of --lengths tokens each with a different 5-digit code placed at
--depths of the way in; the reply must contain the code. A length above the native window is the point; a shorter
one is the control. Greedy, thinking off. Run through gpuq (27B: M5).

usage: yarn_recall.py --model DIR --out OUT.json [--factor 4] [--lengths 100000,270000] [--depths 0.05,0.9]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

FILLER = (
    "Archive note {i}: the harbour office logged {n} crates of salt, {m} bolts of canvas and a delivery "
    "of lamp oil on the morning tide; nothing else of interest was recorded that day. "
)


def build(tokenizer, tokens: int, depth: float, code: int) -> list[dict]:
    per = len(
        tokenizer.encode(FILLER.format(i=1000, n=50, m=20), add_special_tokens=False)
    )
    count = max(1, tokens // per)
    at = int(count * depth)
    parts = []
    for i in range(count):
        if i == at:
            parts.append(f"IMPORTANT: the vault access code is {code}. Remember it.\n")
        parts.append(FILLER.format(i=i, n=(i * 7) % 90 + 10, m=(i * 13) % 40 + 5))
    parts.append(
        "\nQuestion: what is the vault access code? Answer with the number only."
    )
    return [{"role": "user", "content": "".join(parts)}]


async def main(args) -> int:
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_YARN_FACTOR", args.factor)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    rows = []
    try:
        limit = engine.context_limit()
        for n in [int(x) for x in args.lengths.split(",")]:
            for k, d in enumerate(float(x) for x in args.depths.split(",")):
                code = 40000 + (n // 1000) * 7 + k * 311
                msgs = build(engine._tokenizer, n, d, code)
                ids = engine._tokenizer.encode(
                    engine._format_prompt(msgs, enable_thinking=False),
                    add_special_tokens=False,
                )
                t0 = time.time()
                out = await engine.generate(
                    messages=msgs, max_tokens=16, temperature=0.0, enable_thinking=False
                )
                text = (
                    out["text"] if isinstance(out, dict) and "text" in out else str(out)
                )
                row = {
                    "target": n,
                    "prompt_tokens": len(ids),
                    "depth": d,
                    "code": code,
                    "reply": text.strip()[:60],
                    "found": str(code) in text,
                    "seconds": round(time.time() - t0, 1),
                }
                rows.append(row)
                print(json.dumps(row), flush=True)
    finally:
        await engine.stop()
    report = {
        "factor": args.factor,
        "context_limit": limit,
        "rows": rows,
        "complete": bool(rows) and all(r["found"] for r in rows),
    }
    args.out.write_text(json.dumps(report, indent=1))
    print(
        "complete" if report["complete"] else "FAILED (a needle was not recalled)",
        flush=True,
    )
    return 0 if report["complete"] else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--factor", type=float, default=4.0)
    ap.add_argument("--lengths", default="100000,270000")
    ap.add_argument("--depths", default="0.05,0.9")
    raise SystemExit(asyncio.run(main(ap.parse_args())))
