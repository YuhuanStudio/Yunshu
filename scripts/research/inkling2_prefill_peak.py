"""Prefill peak memory, cold TTFT and greedy tokens of Inkling-2-Mini at a long prompt, per prefill atom size (Traits.prefill_chunk).

    inkling2_prefill_peak.py --model DIR --out F [--sentences 9000] [--chunks 0,512,256]      (gpuq only; one engine per arm)

Arm 0 is the driver's own atoms (512, then 2048 from position 16384). Each arm: reset the MLX peak, one greedy request (24 tokens) with
logprobs, then report prompt_tokens, time to the first token, MLX peak (GiB) over the resident set before the request, and the token
ids. The arms must produce the same tokens (or logprobs within bf16 noise): the atom size is the only difference. Exit 1 when tokens differ."""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import gc
import json
import sys
import time

SENTENCE = "The quick brown fox jumps over the lazy dog near the quiet river bank. "


async def arm(path: str, chunk: int, sentences: int) -> dict:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.arch import registry
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_APC_DISK", False)
    real = registry.traits

    def traits(*a, **k):
        t = real(*a, **k)
        return dataclasses.replace(t, prefill_chunk=chunk)

    registry.traits = traits
    try:
        eng = Engine(path, EngineConfig(prefill_step_size=2048))
        await eng.start()
        mx.eval(mx.zeros(1))
        mx.clear_cache()
        base = mx.get_active_memory() / 2**30
        mx.reset_peak_memory()
        text = SENTENCE * sentences + "\nSay OK."
        t0 = time.monotonic()
        first = None
        ids: list[int] = []
        prompt_tokens = 0
        async for o in eng.generate_stream(
            messages=[{"role": "user", "content": text}],
            max_tokens=24,
            temperature=0,
            logprobs=True,
            top_logprobs=1,
        ):
            if first is None and (o.new_token_ids or o.logprobs):
                first = time.monotonic() - t0
            prompt_tokens = o.prompt_tokens or prompt_tokens
            ids += [e["token_id"] for e in (o.logprobs or [])]
        peak = mx.get_peak_memory() / 2**30
        out = {
            "chunk": chunk,
            "prompt_tokens": prompt_tokens,
            "ttft_s": round(first or -1, 1),
            "resident_gib": round(base, 2),
            "peak_gib": round(peak, 2),
            "tokens": ids,
        }
        await eng.stop()
        del eng
        return out
    finally:
        registry.traits = real
        gc.collect()


async def main_async(a) -> int:
    rows = []
    for chunk in [int(x) for x in a.chunks.split(",")]:
        row = await arm(a.model, chunk, a.sentences)
        print(
            "ARM",
            json.dumps({k: v for k, v in row.items() if k != "tokens"}),
            flush=True,
        )
        rows.append(row)
    same = all(r["tokens"] == rows[0]["tokens"] for r in rows)
    print(
        "TOKENS",
        "EQUAL" if same else "DIFFER",
        [r["tokens"][:12] for r in rows],
        flush=True,
    )
    with open(a.out, "w") as f:
        json.dump({"rows": rows, "tokens_equal": same, "complete": True}, f)
    return 0 if same else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument(
        "--sentences", type=int, default=9000
    )  # about 14 tokens each: ~126K tokens
    ap.add_argument("--chunks", default="0,512,256")
    a = ap.parse_args()
    return asyncio.run(main_async(a))


if __name__ == "__main__":
    sys.exit(main())
