"""Real-checkpoint unload check: Engine.stop() gives the weights back (active MLX memory returns to the pre-load level).

    scripts/dev/gpuq run --label unload-real -- python scripts/verify/unload_memory_real.py /path/to/text-model

Two load / generate / stop cycles; prints the table and exits 1 when a cycle keeps more than the allowance resident.
"""

from __future__ import annotations

import asyncio
import gc
import sys

import mlx.core as mx

ALLOWANCE = 64 << 20


def active() -> int:
    mx.synchronize()
    mx.clear_cache()
    gc.collect()
    return int(mx.get_active_memory())


async def cycle(path: str) -> tuple[int, int, int]:
    from yunshu_engine.batch_runner import RunStats
    from yunshu_engine.engine import Engine

    before = active()
    eng = Engine(path)
    await eng.start()
    ids = eng._tokenizer.encode("hello there, how are you today?")
    list(
        eng._batch_runner.iter_tokens(
            ids, max_tokens=8, stats=RunStats(), allow_draft=False
        )
    )
    loaded = active()
    await eng.stop()
    del eng, ids
    await asyncio.sleep(0.5)
    return before, loaded, active()


def main() -> int:
    path = sys.argv[1]
    bad = False
    for i in range(2):
        before, loaded, after = asyncio.run(cycle(path))
        held = after - before
        print(
            f"cycle {i}: before {before / 1e6:.1f} MB, loaded {loaded / 1e6:.1f} MB, after stop {after / 1e6:.1f} MB, held {held / 1e6:.1f} MB"
        )
        bad |= held > ALLOWANCE or loaded - before < 100 << 20
    print("PASS" if not bad else "FAIL")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
