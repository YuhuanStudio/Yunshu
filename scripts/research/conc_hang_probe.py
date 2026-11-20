"""Repro of the tiny Flash-Next `tiny_solo_equals_concurrent_8` hang, in one process, with every thread's stack dumped when it stalls.

Starts the engine on a checkpoint, runs the cell's n prompts at once (the same text as the cell) and, if the batch has not finished after
``--dump-after`` seconds, writes all thread stacks (faulthandler) to stderr and exits 3. Exit 0 = finished (prints per-request token counts).
Run through gpuq: ``gpuq submit --label verify2-conc-hang -- python scripts/research/conc_hang_probe.py --model DIR [--n 8]``.
"""

from __future__ import annotations

import argparse
import asyncio
import faulthandler
import sys
import time


def prompts(n: int, filler: str) -> list[str]:
    return [
        f"[session probe request {i}] "
        + filler[: 400 + 300 * i]
        + f"\nQuestion: what is {i + 3} times {i + 7}?"
        for i in range(n)
    ]


async def run(a) -> int:
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig
    from yunshu_verify.executors.identity import FILLER

    settings.set_override("YUNSHU_APC_DISK", False)
    eng = Engine(a.model, EngineConfig(prefill_step_size=2048))
    await eng.start()
    ps = prompts(a.n, FILLER)

    async def one(q: str) -> int:
        k = 0
        async for _ in eng.generate_stream(
            messages=[{"role": "user", "content": q}],
            max_tokens=a.max_tokens,
            temperature=0,
            enable_thinking=False,
        ):
            k += 1
        return k

    faulthandler.dump_traceback_later(a.dump_after, exit=True, file=sys.stderr)
    t0 = time.monotonic()
    counts = await asyncio.gather(*(one(q) for q in ps))
    faulthandler.cancel_dump_traceback_later()
    print(
        f"finished {a.n} rows in {time.monotonic() - t0:.2f}s tokens={counts}",
        flush=True,
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--dump-after", type=float, default=60.0)
    a = ap.parse_args(argv)
    return asyncio.run(run(a))


if __name__ == "__main__":
    sys.exit(main())
