"""Does a disk-tier APC hit take the same linear routes and give the same bits as a RAM hit and a cold prefill?

Run through gpuq, phases in order, one process each:
  textapc_disk_route.py MODEL --root DIR --phase store   # P (stored to disk), then P2 = P + extra (RAM hit)
  textapc_disk_route.py MODEL --root DIR --phase disk    # fresh engine, same disk dir: P2 (disk hit)
  textapc_disk_route.py MODEL --root DIR --phase cold    # fresh engine, empty disk dir: P2 (cold)
Each writes ROOT/<phase>.json: text, logprobs, cached_tokens and the linear-route counts of P2's request.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def prompts() -> tuple[str, str]:
    para = "The quick brown fox jumps over the lazy dog near the river bank number %d. "
    base = "".join(para % i for i in range(160))
    return base, base + "Now, in short, name three rivers and stop."


async def main(a) -> int:
    root = Path(a.root)
    disk = root / ("disk_cold" if a.phase == "cold" else "disk")
    disk.mkdir(parents=True, exist_ok=True)
    os.environ.update(
        YUNSHU_VLM_APC_DISK="1",
        YUNSHU_VLM_APC_DISK_DIR=str(disk),
        YUNSHU_VLM_APC_PERSIST="store",
    )
    from yunshu_engine.blocks import linear
    from yunshu_engine.vlm_engine import VLMEngine

    counts: collections.Counter = collections.Counter()
    orig = linear.linear_route

    def spy(m, k, n, bits, group, tiled, *, split, stock_rows):
        r = orig(m, k, n, bits, group, tiled, split=split, stock_rows=stock_rows)
        counts[
            (("m<=48" if m <= 48 else "m>48"), "split" if split else "nosplit", r.name)
        ] += 1
        return r

    linear.linear_route = spy
    eng = VLMEngine(a.model)
    await eng.start()
    p1, p2 = prompts()

    async def ask(text):
        counts.clear()
        out = await eng.generate(
            messages=[{"role": "user", "content": text}],
            max_tokens=24,
            temperature=0.0,
            enable_thinking=False,
            logprobs=True,
        )
        lp = [(t["token_id"], t["logprob"]) for t in out.get("logprobs") or []]
        return {
            "text": out.get("text"),
            "cached": out.get("cached_tokens"),
            "prompt_tokens": out.get("prompt_tokens"),
            "logprobs": lp,
            "routes": {"|".join(k): v for k, v in sorted(counts.items())},
        }

    res = {}
    if a.phase == "store":
        res["p1"] = await ask(p1)
        await asyncio.sleep(3)  # write-behind persistence
        res["ram"] = await ask(p2)
    else:
        res[a.phase] = await ask(p2)
    (root / f"{a.phase}.json").write_text(json.dumps(res, indent=1))
    print(
        json.dumps(
            {
                k: {x: v[x] for x in ("cached", "prompt_tokens", "routes")}
                for k, v in res.items()
            },
            indent=1,
        )
    )
    await eng.stop()
    return 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--root", required=True)
    p.add_argument("--phase", choices=["store", "disk", "cold"], required=True)
    raise SystemExit(asyncio.run(main(p.parse_args())))
