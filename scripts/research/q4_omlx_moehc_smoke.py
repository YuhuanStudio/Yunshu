"""GPU smoke for Qwen4 stage 1 (YUNSHU_QWEN4_OMLX_DECODE): 1-row greedy decode, tok/s and engagement counters.

Run once per flag value in its own process (the flag is read at load):

    python scripts/research/q4_omlx_moehc_smoke.py --model /path/to/checkpoint --flag off --tokens 200
    python scripts/research/q4_omlx_moehc_smoke.py --model /path/to/checkpoint --flag on  --tokens 200

The model path is required (no default). Exits nonzero when the run fails, or when the flag is on and no
engagement counter moved (a silent decline is a failure, not a benchmark).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import time

import mlx.core as mx


async def run(model: str, tokens: int) -> dict:
    from yunshu_engine import engagement, fallbacks
    from yunshu_engine.engine import Engine

    engine = Engine(model)
    await engine.start()
    loaded_gib = round(mx.get_active_memory() / 2**30, 3)
    # warmup: one short generation so Metal compilation and caches are not timed
    async for out in engine.generate_stream(
        messages=[{"role": "user", "content": "Hello."}],
        max_tokens=16,
        temperature=0.0,
        enable_thinking=False,
    ):
        if out.finished:
            break
    prompt = [
        {"role": "user", "content": "Write a short story about a lighthouse keeper."}
    ]
    first_at = None
    count = 0
    t0 = time.time()
    async for out in engine.generate_stream(
        messages=prompt, max_tokens=tokens, temperature=0.0, enable_thinking=False
    ):
        if out.new_text:
            if first_at is None:
                first_at = time.time()
            count += 1
        if out.finished:
            break
    end = time.time()
    await engine.stop()
    decode_s = end - (first_at or t0)
    return {
        "tokens": count,
        "active_gib_after_load": loaded_gib,
        "decode_tok_s": round((count - 1) / decode_s, 2) if decode_s > 0 else None,
        "ttft_s": round((first_at or t0) - t0, 3),
        "engagement": {k: v for k, v in engagement.snapshot().items() if "omlx" in k},
        "fallbacks": {
            k: v
            for k, v in fallbacks.counts().items()
            if "omlx" in k or "moe" in k or "tf_" in k
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--flag", choices=("on", "off"), required=True)
    parser.add_argument("--tokens", type=int, default=600)
    args = parser.parse_args()
    os.environ["YUNSHU_QWEN4_OMLX_DECODE"] = "1" if args.flag == "on" else "0"
    try:
        result = asyncio.run(run(args.model, args.tokens))
    except Exception as exc:  # noqa: BLE001 - the smoke reports the failure and exits nonzero
        print(json.dumps({"flag": args.flag, "error": repr(exc)}))
        return 1
    result["flag"] = args.flag
    print(json.dumps(result, default=str))
    if args.flag == "on":
        hits = sum(
            v.get("count", 0)
            for k, v in result["engagement"].items()
            if k == "qwen4_omlx_moe"
        )
        if hits == 0:
            print(
                "FAIL: flag on but no qwen4_omlx_moe engagement",
                file=sys.stderr,
            )
            return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
