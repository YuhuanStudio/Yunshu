"""What the MTP draft allocator sees and picks on a lone Qwen4 row (GPU; submit through gpuq).

    python mtp_depth_trace.py MODEL OUT.json

Wraps ``RoundDriver._depths``: every call is tallied (depth histogram) and every 25th records chain_ms, the lone-row cost curve
points, the row's per-depth acceptance rates and the chosen depth. Greedy code prompt, 700 tokens. Fails closed when fewer than
50 allocator calls were seen.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import Counter


def summarize(samples: list[dict], hist: Counter) -> dict:
    total = sum(hist.values())
    return {
        "calls": total,
        "depth_hist": {str(k): v for k, v in sorted(hist.items())},
        "mean_depth": round(sum(k * v for k, v in hist.items()) / max(total, 1), 3),
        "samples": samples[:40],
    }


async def main(model: str, out: str) -> int:
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver.driver import RoundDriver
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", "mtp")
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    hist: Counter = Counter()
    samples: list[dict] = []
    orig = RoundDriver._depths

    def depths(self, ready):
        got = orig(self, ready)
        for d in got:
            hist[d] += 1
        if sum(hist.values()) % 25 == 0 and ready:
            fixed = len(self.batch.rows)
            samples.append(
                {
                    "chain_ms": round(self.chain_ms, 3),
                    "curve": {
                        k: round(v, 2)
                        for k, v in self._cost_curve(fixed).points.items()
                    },
                    "rates": [round(x, 3) for x in ready[0].rates[:4]],
                    "depth": got[0],
                }
            )
        return got

    RoundDriver._depths = depths
    prompt = "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests. Do not stop early."
    n = 0
    async for _ in engine.generate_stream(
        messages=[{"role": "user", "content": prompt}],
        max_tokens=700,
        temperature=0,
        enable_thinking=False,
    ):
        n += 1
    res = summarize(samples, hist)
    res["tokens"] = n
    print(json.dumps(res), flush=True)
    if res["calls"] < 50:
        print("FAIL: too few allocator calls", flush=True)
        return 2
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1], sys.argv[2])))
