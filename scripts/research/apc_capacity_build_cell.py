"""T1 cell: building a real engine for a non-27B model records apc_capacity_unmeasured exactly once."""

import asyncio
import json
import sys


async def main(model: str) -> int:
    from yunshu_engine import fallbacks
    from yunshu_engine.engine import Engine

    fallbacks.reset()
    engine = Engine(model, text_mode=True)
    await engine.start()
    try:
        backend = engine._apc_backend
        count = fallbacks.counts().get("apc_capacity_unmeasured", {}).get("count", 0)
        row = {"model": model, "apc_backend": backend is not None, "count": count}
        print(json.dumps(row), flush=True)
        return 0 if backend is not None and count == 1 else 1
    finally:
        await engine.stop()


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1])))
