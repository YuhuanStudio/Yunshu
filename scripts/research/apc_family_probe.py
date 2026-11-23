"""APC eligibility of one checkpoint on the served Engine (T-135): is the prefix cache on, does a repeat hit it, and does the
hit reproduce the cold reply?

Three greedy requests over one long prompt: cold, exact repeat, and the prompt extended by a sentence. ``judge`` is pure
(the CPU unit test feeds it replies); the engine imports inside ``run``.

    gpuq submit -- python scripts/research/apc_family_probe.py MODEL
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

PARAGRAPH = (
    "The harbour town kept its records in long ledgers, each page ruled by hand, each entry dated and initialled by the "
    "clerk on duty. "
)


def judge(cold: dict, repeat: dict, extend: dict, backend_on: bool) -> dict[str, Any]:
    """``eligible``: the backend exists and the repeat restored tokens; ``hit_equals_cold``: the repeat's text is the
    cold text. The extension must also restore a prefix (a cache that serves only exact repeats is a different feature)."""
    hit = int(repeat.get("cached_tokens") or 0)
    ext = int(extend.get("cached_tokens") or 0)
    out = {
        "backend_on": backend_on,
        "cold_cached": int(cold.get("cached_tokens") or 0),
        "repeat_cached": hit,
        "extend_cached": ext,
        "hit_equals_cold": repeat.get("text") == cold.get("text"),
    }
    out["eligible"] = bool(backend_on and hit > 0 and ext > 0)
    out["ok"] = bool(out["eligible"] and out["hit_equals_cold"])
    return out


async def run(model_path: str, repeats: int) -> dict[str, Any]:
    from yunshu_engine import fallbacks
    from yunshu_engine.engine import Engine

    eng = Engine(model_path)
    await eng.start()
    try:
        body = PARAGRAPH * repeats
        msgs = [
            {"role": "user", "content": body + "Summarise the above in one sentence."}
        ]
        longer = [
            {
                "role": "user",
                "content": body
                + "One more note was added at the end. Summarise the above in one sentence.",
            }
        ]
        kw = {"max_tokens": 24, "temperature": 0.0}
        cold = await eng.generate(messages=msgs, **kw)
        repeat = await eng.generate(messages=msgs, **kw)
        extend = await eng.generate(messages=longer, **kw)
        result = judge(
            cold, repeat, extend, getattr(eng, "_apc_backend", None) is not None
        )
        result["prompt_tokens"] = cold.get("prompt_tokens")
        result["fallbacks"] = fallbacks.counts()
        return result
    finally:
        await eng.stop()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--repeats", type=int, default=90)
    args = ap.parse_args()
    result = asyncio.run(run(args.model, args.repeats))
    print("PROBE_RESULT " + json.dumps(result, sort_keys=True, default=str), flush=True)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
