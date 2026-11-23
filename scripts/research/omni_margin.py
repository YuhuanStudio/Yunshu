"""Top-2 logit margin of every Thinker step on the CURRENT stream path (research-only).

Used to judge a golden mismatch between the stream path and the driver path: when the first differing step's margin
is within bf16 noise, the flip is a near tie (different summation order), not a defect.

    python scripts/research/omni_margin.py MODEL --image IMG --text "..." --step 26 --out margins.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys


def top2(logits: list[float]) -> dict:
    """Best two entries of a logits row: ids, values and their gap."""
    order = sorted(range(len(logits)), key=lambda i: -logits[i])[:2]
    return {
        "ids": order,
        "values": [logits[i] for i in order],
        "margin": logits[order[0]] - logits[order[1]],
    }


async def _run(args) -> list[dict]:
    import mlx.core as mx
    from mlx_vlm.models.qwen3_omni_moe import qwen3_omni_moe as mod

    from yunshu_engine.omni_engine import OmniEngine

    rows: list[dict] = []
    real = mod.make_sampler

    def wrapped(*a, **k):
        inner = real(*a, **k)

        def sample(logits):
            flat = logits.astype(mx.float32).reshape(-1)
            rows.append(top2(flat.tolist()))
            return inner(logits)

        return sample

    mod.make_sampler = wrapped
    engine = OmniEngine(args.model_path, talker_temperature=0.0)
    async for _ in engine.stream(
        args.text, image_path=args.image, thinker_max_new_tokens=args.step + 2
    ):
        pass
    return rows


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("model_path")
    p.add_argument("--image", required=True)
    p.add_argument("--text", default="What is shown in this picture?")
    p.add_argument("--step", type=int, default=26)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    rows = asyncio.run(_run(args))
    if len(rows) <= args.step:
        print("fewer sampler calls than --step", file=sys.stderr)
        return 3
    with open(args.out, "w") as f:
        json.dump(rows, f)
    print(f"step {args.step}: {rows[args.step]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
