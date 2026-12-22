"""One arm of a base / candidate comparison of the served routed-MoE prefill: long prompts through ``Engine``.

Run once per source tree (PYTHONPATH picks it) and compare: tokens and their log-probabilities must be identical.

    PYTHONPATH=<tree>/python python scripts/research/moe_prefill_serve_compare.py MODEL_DIR OUT.json
    python scripts/research/moe_prefill_serve_compare.py --compare BASE.json CAND.json
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys
from pathlib import Path

# prompt lengths in words: the short one stays under the route floor, the long ones pass it
PROMPTS = {"short": 120, "mid": 900, "long": 4000}


def prompt_text(words: int) -> str:
    body = " ".join(
        f"item {i} weighs {i * 37 % 101} grams and sits on shelf {i % 13}."
        for i in range(words // 10)
    )
    return body + " Which shelf holds item 57? Explain."


def differences(base: dict, cand: dict) -> list[str]:
    """Prompt names whose served result differs, or that either arm did not produce."""
    bad = []
    for name in PROMPTS:
        a, b = base.get(name), cand.get(name)
        if not a or not b or not a.get("text") or a != b:
            bad.append(name)
    return bad


async def run(model: str) -> dict:
    from yunshu_engine import engagement
    from yunshu_engine.engine import Engine

    engine = Engine(model)
    await engine.start()
    out: dict = {}
    try:
        for name, words in PROMPTS.items():
            got = await engine.generate(
                messages=[{"role": "user", "content": prompt_text(words)}],
                max_tokens=48,
                temperature=0.0,
                enable_thinking=False,
                logprobs=True,
                top_logprobs=3,
            )
            out[name] = {
                k: got.get(k) for k in ("text", "prompt_tokens", "logprobs") if k in got
            }
    finally:
        await engine.stop()
    counts = engagement.snapshot()
    print(
        "engaged:",
        {k: v["count"] for k, v in counts.items() if "moe" in k or "fused" in k},
        flush=True,
    )
    return out


def main(argv: list[str]) -> int:
    if argv[0] == "--compare":
        base, cand = (json.loads(Path(p).read_text()) for p in argv[1:3])
        bad = differences(base, cand)
        print(json.dumps({"differs": bad, "prompts": list(PROMPTS)}))
        return int(bool(bad))
    os.environ.setdefault("YUNSHU_APC_DISK", "0")
    logging.basicConfig(level=logging.INFO)  # the load log carries the self-test time
    out = asyncio.run(run(argv[0]))
    Path(argv[1]).write_text(json.dumps(out, default=str))
    return 0 if all(v.get("text") for v in out.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
