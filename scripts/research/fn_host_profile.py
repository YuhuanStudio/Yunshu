"""Host-side cost of one Flash-Next MTP round: cProfile self time of the Python that builds the verify graph.

Run through gpuq (no interposer needed). Phase 1 times FlashNextBatch.forward (the verify graph build, which
includes the layer loop's async_eval submissions) and the whole _decode_step without a profiler; phase 2
repeats with cProfile around ``_decode_step`` only and ranks functions by self time (MLX ops appear as builtins).

  fn_host_profile.py --model PACK --ctx 1024 --out host.json
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import io
import json
import pstats
import time
from pathlib import Path

TEXT = (
    "The lighthouse stood at the edge of the cliff, its white tower weathered by a hundred winters. "
    "Every evening the keeper climbed the spiral stairs, trimmed the wick, and watched the ships pass "
    "far below. In the morning he wrote the weather in a worn ledger. "
)


async def run(args) -> int:
    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver import driver as drv
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", "mtp")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    S = {"mode": "off", "fwd": [], "step": [], "prof": cProfile.Profile(), "n": 0}
    ofwd, ostep = fn.FlashNextBatch.forward, drv.RoundDriver._decode_step

    def fwd(self, lens, tokens):
        if S["mode"] == "off":
            return ofwd(self, lens, tokens)
        t = time.perf_counter()
        out = ofwd(self, lens, tokens)
        S["fwd"].append((time.perf_counter() - t) * 1e3)
        return out

    def step(self):
        if S["mode"] == "off":
            return ostep(self)
        t = time.perf_counter()
        if S["mode"] == "prof":
            S["prof"].enable()
        try:
            return ostep(self)
        finally:
            if S["mode"] == "prof":
                S["prof"].disable()
            S["step"].append((time.perf_counter() - t) * 1e3)

    import mlx.core as mx

    oae = mx.async_eval

    def ae(*a, **k):
        if S["mode"] != "time":
            return oae(*a, **k)
        t = time.perf_counter()
        r = oae(*a, **k)
        S["ae"].append((time.perf_counter() - t) * 1e3)
        return r

    S["ae"] = []
    mx.async_eval = ae
    fn.FlashNextBatch.forward, drv.RoundDriver._decode_step = fwd, step
    tok = engine._processor.tokenizer
    prompt = tok.decode(tok.encode(TEXT * (args.ctx // 36 + 1))[: args.ctx])

    async def go(max_tokens, mode_at, mode, stop_after):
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
            if n == mode_at:
                S["mode"] = mode
                S["fwd"].clear()
                S["step"].clear()
                S["ae"].clear()
            if S["mode"] != "off" and len(S["step"]) >= stop_after:
                S["mode"] = "off"
        return n

    await go(48, 0, "off", 0)
    await go(500, 60, "time", 150)
    out = {
        "ctx": args.ctx,
        "plain": {
            "fwd_ms": sum(S["fwd"]) / max(len(S["fwd"]), 1),
            "step_ms": sum(S["step"]) / max(len(S["step"]), 1),
            "rounds": len(S["step"]),
            "forwards": len(S["fwd"]),
            "async_eval_ms_per_step": sum(S["ae"]) / max(len(S["step"]), 1),
            "async_eval_calls_per_step": len(S["ae"]) / max(len(S["step"]), 1),
        },
    }
    await go(500, 60, "prof", 150)
    rounds = len(S["step"])
    st = pstats.Stats(S["prof"])
    rows = []
    for (f, l, name), (cc, nc, tt, ct, _) in st.stats.items():
        rows.append(
            {
                "fn": f"{Path(f).name}:{l}:{name}",
                "calls_per_round": round(nc / rounds, 2),
                "self_ms_per_round": round(tt * 1e3 / rounds, 3),
                "cum_ms_per_round": round(ct * 1e3 / rounds, 3),
            }
        )
    rows.sort(key=lambda r: -r["self_ms_per_round"])
    out["profiled_step_ms"] = sum(S["step"]) / max(rounds, 1)
    out["top_self"] = rows[:45]
    out["total_self_ms_per_round"] = round(sum(r["self_ms_per_round"] for r in rows), 3)
    args.out.write_text(json.dumps(out, indent=1))
    print(
        json.dumps(
            {
                k: out[k]
                for k in ("plain", "profiled_step_ms", "total_self_ms_per_round")
            }
        ),
        "complete",
    )
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--out", type=Path, required=True)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
