"""Where one decode round's host CPU time goes (MS-012): a thread-time cProfile of ``RoundDriver._decode_step``.

Run only through gpuq (it loads the real engine on a real checkpoint):

    scripts/dev/gpuq submit --label host-profile-27b-mtp --priority 3 --mem-gb 40 -- \
        python scripts/research/host_step_profile.py --model <dir> --mode mtp --out <json>

The profiled clock is the MLX thread's ``time.thread_time`` (GPU wait is asleep, so excluded), the same clock ``yunshu-verify
refequiv`` reports as ``host_us_per_round``. Output: per-round host us (profiler off, the number to compare with refequiv),
then the profiled rounds' top functions by own time and by cumulative time per round, and own time summed by source file.
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import json
import os
import pstats
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from yunshu_verify.refequiv import worker  # noqa: E402

WARM_STEPS = 6  # decode steps carrying the join, not measured
PROFILED_STEPS = 24


async def main(args) -> int:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver.driver import RoundDriver
    from yunshu_engine.types import EngineConfig

    if args.mode == "mtp":
        settings.set_override("YUNSHU_DRAFT", "mtp")
    elif args.mode == "plain":
        settings.set_override("YUNSHU_DRAFT", "off")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(args.model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    tok = worker.tokenizer_of(engine)

    state = {"i": 0, "on": False, "host": [], "profiled": 0}
    prof = cProfile.Profile(time.thread_time)
    dec = RoundDriver._decode_step

    def decode(driver):
        state["i"] += 1
        i = state["i"]
        if i <= WARM_STEPS or not state["on"]:
            return dec(driver)
        profiled = state["profiled"] < PROFILED_STEPS and (i // 2) % 2 == 0
        c0 = time.thread_time()
        if profiled:
            state["profiled"] += 1
            prof.enable()
        try:
            return dec(driver)
        finally:
            if profiled:
                prof.disable()
            else:
                state["host"].append((time.thread_time() - c0) * 1e6)

    RoundDriver._decode_step = decode

    async def go(max_tokens: int) -> int:
        n = 0
        async for _ in engine.generate_stream(
            messages=[
                {
                    "role": "user",
                    "content": worker.prompt_of(tok, args.ctx)
                    + "\nContinue the story at length.",
                }
            ],
            max_tokens=max_tokens,
            temperature=0,
            enable_thinking=False,
        ):
            n += 1
        return n

    await go(24)
    state["i"], state["on"] = 0, True
    wall0 = time.perf_counter()
    produced = await go(args.tokens)
    wall_ms_per_token = (time.perf_counter() - wall0) * 1e3 / max(1, produced)
    stats = pstats.Stats(prof)
    rounds = max(1, state["profiled"])
    rows = []
    by_file: dict[str, float] = {}
    for (fn, line, name), (_cc, nc, tt, ct, _callers) in stats.stats.items():  # type: ignore[attr-defined]
        rows.append(
            {
                "fn": f"{os.path.basename(fn)}:{line}:{name}",
                "calls_per_round": nc / rounds,
                "own_us_per_round": tt / rounds * 1e6,
                "cum_us_per_round": ct / rounds * 1e6,
            }
        )
        by_file[os.path.basename(fn)] = by_file.get(os.path.basename(fn), 0.0) + tt
    host = sorted(state["host"])
    out = {
        "mode": args.mode,
        "ctx": args.ctx,
        "wall_ms_per_token": round(wall_ms_per_token, 3),
        "rounds_profiled": rounds,
        "host_us_unprofiled_median": host[len(host) // 2] if host else None,
        "host_us_unprofiled_n": len(host),
        "profiled_total_us_per_round": sum(by_file.values()) / rounds * 1e6,
        "own_us_by_file": {
            k: v / rounds * 1e6
            for k, v in sorted(by_file.items(), key=lambda kv: -kv[1])[:25]
        },
        "top_own": sorted(rows, key=lambda r: -r["own_us_per_round"])[:50],
        "top_cum": sorted(rows, key=lambda r: -r["cum_us_per_round"])[:50],
        "peak_gb": round(mx.get_peak_memory() / 2**30, 2),
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps({k: out[k] for k in out if k not in ("top_own", "top_cum")}))
    print("complete")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mode", choices=("mtp", "dflash", "plain"), default="mtp")
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--out", required=True)
    sys.exit(asyncio.run(main(ap.parse_args())))
