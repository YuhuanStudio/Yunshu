"""MODM A1 gate: a real text model's served request runs through the bound blocks (engagement counter > 0).

Starts the engine in text mode on MODEL_DIR, serves one prompt (prefill + a few decode tokens) and reads the engagement
counter ``<block>_native`` (default ``plain_gqa_native``). Exit 0 = counter > 0, 1 = the block never ran, 2 = load or
generation failed.

usage: modm_native_engaged.py MODEL_DIR [--counter plain_gqa_native]
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def verdict(snapshot: dict, counter: str) -> tuple[int, str]:
    n = int((snapshot.get(counter) or {}).get("count", 0))
    if n <= 0:
        return 1, f"FAIL {counter} == 0: the bound block never ran"
    return 0, f"PASS {counter} == {n}"


async def run(model: str, counter: str) -> int:
    from yunshu_engine import engagement
    from yunshu_engine.engine import Engine

    engine = Engine(model, text_mode=True)
    await engine.start()
    engagement.reset()
    prompt = "Describe the water cycle in detail. " * 12
    out = await engine.generate(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=8,
        temperature=0.0,
        enable_thinking=False,
    )
    print("generated:", repr(out.get("text", ""))[:80], flush=True)
    snap = engagement.snapshot()
    print("engagement:", {k: v["count"] for k, v in snap.items()}, flush=True)
    rc, text = verdict(snap, counter)
    print(text, flush=True)
    await engine.stop()
    return rc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--counter", default="plain_gqa_native")
    a = ap.parse_args()
    try:
        return asyncio.run(run(a.model, a.counter))
    except Exception as exc:
        print(f"FAILED {type(exc).__name__}: {exc}", flush=True)
        return 2


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
