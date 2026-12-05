"""Primitive census of one Flash-Next / Qwen4 plain decode step (GPU; submit through gpuq).

    python fn_graph_census.py --model DIR --out OUT.json [--steps 10]

Every ``mx.async_eval`` of a decode step is intercepted and its lazy graph dumped with ``mx.export_to_dot``; the nodes are counted
by primitive name (deduplicated by node id inside a step). A primitive is not always a dispatch: reshapes, broadcasts and the
like are views (listed in VIEWS), so ``dispatch_like`` is the node count without them. The census is per step (mean over
``--steps`` steps after a warm-up) and ranks the primitives that produce the dispatches, so a chain made of many small elementwise
nodes (the candidates for ``mx.compile`` or a fused kernel) shows next to the ones that are one kernel each.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import io
import json
import re
from pathlib import Path

VIEWS = {
    "Reshape",
    "Broadcast",
    "Squeeze",
    "ExpandDims",
    "Transpose",
    "AsStrided",
    "Depends",
    "StopGradient",
    "View",
}
NODE = re.compile(r'^\{?\s*(\d+)\s*\[label\s*=\s*"([^"]*)"', re.M)


def parse_dot(text: str) -> dict[str, str]:
    """node id -> label of a dot dump (a node line is ``"id" [label="Name"]`` or ``id [label=Name]``)."""
    return {m.group(1): m.group(2).split("\\n")[0] for m in NODE.finditer(text)}


def census(graphs: list[dict[str, str]]) -> dict:
    """Primitive counts of one step: the sum over its async_eval graphs (an evaluated array leaves the graph, and node ids are
    addresses that the allocator reuses between graphs, so the graphs are not merged by id)."""
    counts: collections.Counter = collections.Counter()
    for g in graphs:
        counts.update(g.values())
    nodes = sum(counts.values())
    views = sum(n for k, n in counts.items() if k in VIEWS)
    return {
        "nodes": nodes,
        "dispatch_like": nodes - views,
        "by_primitive": dict(counts.most_common()),
    }


async def run(args) -> int:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver import driver as drv
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", "off")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    S: dict = {"on": False, "graphs": [], "steps": []}
    ostep, oae = drv.RoundDriver._decode_step, mx.async_eval

    def ae(*a, **k):
        if S["on"]:
            buf = io.StringIO()
            from mlx.utils import tree_flatten

            arrays = [
                v
                for _, v in tree_flatten(
                    list(a), is_leaf=lambda x: isinstance(x, mx.array)
                )
                if isinstance(v, mx.array)
            ]
            if arrays:
                mx.export_to_dot(buf, *arrays)
            S.setdefault("sample", buf.getvalue()[:1500])
            S["graphs"].append(parse_dot(buf.getvalue()))
        return oae(*a, **k)

    def step(self):
        S["graphs"] = []
        try:
            return ostep(self)
        finally:
            if S["on"]:
                S["steps"].append(census(S["graphs"]))

    mx.async_eval = ae
    drv.RoundDriver._decode_step = step
    n = 0
    async for _ in engine.generate_stream(
        messages=[
            {
                "role": "user",
                "content": "Write a long essay about the history of the printing press. Do not stop early.",
            }
        ],
        max_tokens=args.steps + 80,
        temperature=0,
        enable_thinking=False,
    ):
        n += 1
        if n == 60:
            S["on"] = True
        if len(S["steps"]) >= args.steps:
            S["on"] = False
    steps = S["steps"]
    if len(steps) < args.steps or not all(s["nodes"] for s in steps):
        print(
            f"census: no graph nodes captured; steps={len(steps)} sample={S.get('sample')!r}",
            flush=True,
        )
        return 2
    keys = collections.Counter()
    for s in steps:
        keys.update(s["by_primitive"])
    out = {
        "steps": len(steps),
        "nodes_per_step": sum(s["nodes"] for s in steps) / len(steps),
        "dispatch_like_per_step": sum(s["dispatch_like"] for s in steps) / len(steps),
        "by_primitive_per_step": {k: v / len(steps) for k, v in keys.most_common()},
    }
    args.out.write_text(json.dumps(out, indent=1))
    print(
        json.dumps({k: v for k, v in out.items() if k != "by_primitive_per_step"}),
        flush=True,
    )
    for k, v in list(out["by_primitive_per_step"].items())[:25]:
        print(f"  {v:8.1f}  {k}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
