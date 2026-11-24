"""Omni engagement probe: triggers each feature on the Qwen3-Omni checkpoint and reads its counter.

One load, one text turn, one empty-prompt call, then an idle wait for the trim. The settings that switch a feature on are
given by the caller through the environment (YUNSHU_KV_PRECISION=int8, YUNSHU_QUANT_MODE=...). Exit 1 when an expected
counter is zero. ``verdicts`` is pure (the CPU unit test feeds it counters); MLX and the engine import inside ``run``.

    gpuq submit -- env YUNSHU_KV_PRECISION=int8 python scripts/research/omni_engagement_probe.py MODEL --expect kv_precision,...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from typing import Any

FEATURES = (
    "kv_precision",
    "weight_quant_on_load",
    "idle_memory_return",
    "gc_policy",
    "wired_limit_generation",
    "empty_prompt_refusal",
    "sdpa_chunk_pre_nax",
    "prefill_stride_rule",
)
# Gated by hardware or model size, not by a bug: the probe records the gate and does not count the cell as failed.
GATED = {
    "wired_limit_generation": "wired_wanted",  # only a model above half the working set raises the limit
    "sdpa_chunk_pre_nax": "pre_nax_device",  # M1-M4 only
}


def verdicts(
    counters: dict[str, int], gates: dict[str, bool], expect: list[str]
) -> dict[str, dict[str, Any]]:
    """Per feature: ``engaged`` (counter > 0), ``gated`` (its gate is closed on this host: not observable here) or
    ``missing`` (expected, counter 0, gate open)."""
    out: dict[str, dict[str, Any]] = {}
    for name in expect:
        n = int(counters.get(name, 0))
        gate = GATED.get(name)
        if n > 0:
            state = "engaged"
        elif gate is not None and not gates.get(gate, False):
            state = "gated"
        else:
            state = "missing"
        out[name] = {"state": state, "count": n, "gate": gate}
    return out


async def run(model_path: str, expect: list[str], idle_s: float) -> dict[str, Any]:
    from yunshu_engine import engagement, idle_memory
    from yunshu_engine.context_budget import EmptyPromptError
    from yunshu_engine.kernels import sdpa_chunk
    from yunshu_engine.omni_engine import OmniEngine

    eng = OmniEngine(model_path)
    await eng.aload()
    text = []
    async for chunk in eng.stream(
        "Say hello in one short sentence.", thinker_max_new_tokens=16
    ):
        if chunk.kind == "text":
            text.append(chunk.data)
    refused = False
    try:
        await asyncio.to_thread(lambda: list(eng._runner.iter_tokens([], max_tokens=1)))
    except EmptyPromptError:
        refused = True
    await asyncio.sleep(idle_s)  # IDLE_TRIM_S + COLLECT_AFTER_S
    counters = {k: v["count"] for k, v in engagement.snapshot().items()}
    gates = {
        "wired_wanted": bool(idle_memory.wired_wanted(eng.model)),
        "pre_nax_device": bool(sdpa_chunk.pre_nax_device()),
    }
    result = {
        "text": "".join(text),
        "empty_prompt_refused": refused,
        "counters": counters,
        "gates": gates,
        "verdicts": verdicts(counters, gates, expect),
    }
    arenas = getattr(eng._served, "_estream_arenas", None)
    if arenas:
        from yunshu_engine import expert_stream

        st = expert_stream.stats(arenas)
        result["expert_stream"] = {
            "arenas": len(arenas),
            "hits": int(st["hits"]),
            "misses": int(st["misses"]),
            "bytes_read": int(st["bytes_read"]),
        }
    await eng.aclose()
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--expect", default=",".join(FEATURES))
    ap.add_argument("--idle-s", type=float, default=40.0)
    args = ap.parse_args()
    expect = [x for x in args.expect.split(",") if x]
    result = asyncio.run(run(args.model, expect, args.idle_s))
    print("PROBE_RESULT " + json.dumps(result, sort_keys=True), flush=True)
    bad = [k for k, v in result["verdicts"].items() if v["state"] == "missing"]
    if not result["text"] or not result["empty_prompt_refused"] or bad:
        print(f"PROBE_FAIL missing={bad} text={bool(result['text'])}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
