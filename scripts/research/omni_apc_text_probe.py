"""Omni text turns on the prefix cache: the same long text turn twice through OmniEngine.stream (the served path, speech tap armed).

Turn 2 must report cached tokens (the Thinker row restores the prompt prefix); a turn with an image must bypass the cache (counter
speech_tap_apc_bypass). Prints ``APC_RESULT {json}``; exit 1 when the text repeat hits nothing.

    gpuq submit -- env PYTHONPATH=python python scripts/research/omni_apc_text_probe.py MODEL
"""

from __future__ import annotations

import asyncio
import json
import sys


async def run(model: str) -> dict:
    from yunshu_engine import engagement
    from yunshu_engine.batch_runner import RunStats
    from yunshu_engine.omni_engine import OmniEngine

    eng = OmniEngine(model)
    await eng.aload()
    seen: list[RunStats] = []
    inner = eng._runner.aiter_tokens

    def spy(*a, **kw):
        kw.setdefault("stats", RunStats())
        seen.append(kw["stats"])
        return inner(*a, **kw)

    eng._runner.aiter_tokens = spy  # type: ignore[method-assign]
    text = (
        "The quick brown fox jumps over the lazy dog. " * 120
    ) + "Reply with one word."
    out = []
    for _ in range(2):
        await asyncio.sleep(3.0)  # let the write-behind store of the first turn finish
        parts = []
        async for chunk in eng.stream(text, thinker_max_new_tokens=8):
            if chunk.kind == "text":
                parts.append(chunk.data)
        out.append("".join(parts))
    # the same prompt through the runner without the speech tap: isolates the tap from the cache itself
    tok = getattr(eng.processor, "tokenizer", eng.processor)
    ids = tok.encode(text)
    plain = []
    diag: list = []
    for _ in range(2):
        st = RunStats()
        await asyncio.to_thread(
            lambda st=st: list(
                inner(ids, max_tokens=4, temperature=0.0, stats=st, allow_draft=False)
            )
        )
        plain.append(int(st.cached_tokens or 0))
        diag.append(
            {
                "used_apc": bool(getattr(st, "used_apc", None)),
                "prompt_tokens": len(ids),
                "driver_apc": type(getattr(eng._runner.driver, "apc", None)).__name__,
                "runner_apc_manager": type(eng._runner.apc_manager).__name__,
                "apc_stride": getattr(eng._served, "_apc_prefill_stride", None),
            }
        )
        await asyncio.sleep(3.0)
    res = {
        "plain_runner_cached_tokens": plain,
        "diag": diag,
        "cached_tokens": [int(s.cached_tokens or 0) for s in seen],
        "texts": out,
        "counters": {k: v["count"] for k, v in engagement.snapshot().items()},
    }
    await eng.aclose()
    return res


def main() -> int:
    res = asyncio.run(run(sys.argv[1]))
    print("APC_RESULT " + json.dumps(res, sort_keys=True), flush=True)
    return 0 if len(res["cached_tokens"]) == 2 and res["cached_tokens"][1] > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
