"""Cost of the Qwen4 MTP draft chain by depth (GPU; submit through gpuq).

    python mtp_draft_cost.py MODEL OUT.json [--tokens 600]

Wraps ``FlashNextHead.draft`` (host dispatch time, unsynced, pass 1; synced total, pass 2) and, in pass 2, its parts
(``_fused_steps`` head forward, ``_greedy`` readout, ``absorb_window``), bucketed by the deepest chain of the call.
Pass 1 host ms is the Python/graph-build time between draft steps; pass 2 synced ms is an upper bound on GPU cost.
Fails closed when fewer than 20 draft calls were seen.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict


def medians(data: dict) -> dict:
    out = {}
    for depth, cats in sorted(data.items()):
        out[depth] = {c: round(statistics.median(v), 3) for c, v in cats.items() if v}
        out[depth]["n"] = len(cats["total"])
    return out


async def main(model: str, out: str, tokens: int) -> int:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", "mtp")
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    state = {"on": False, "synced": False}
    cur: dict[str, float] = defaultdict(float)
    data: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    H = fn.FlashNextHead

    def arrays(x):
        return [v for _, v in tree_flatten(x) if isinstance(v, mx.array)]

    def timed(cat, f):
        def w(self, *a, **k):
            if not (state["on"] and state["synced"]):
                return f(self, *a, **k)
            mx.eval(arrays((a, k)))
            t = time.perf_counter()
            r = f(self, *a, **k)
            mx.eval(arrays(r))
            cur[cat] += (time.perf_counter() - t) * 1e3
            return r

        return w

    for name, cat in (
        ("_fused_steps", "head_fwd"),
        ("_greedy", "readout"),
        ("absorb_window", "absorb"),
    ):
        setattr(H, name, timed(cat, getattr(H, name)))
    from yunshu_engine.arch.qwen4.kernels import tf_hc_forward as tfh
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import hc as tf_hc

    def fn_timed(cat, f):
        def w(*a, **k):
            if not (state["on"] and state["synced"] and state.get("in_fused")):
                return f(*a, **k)
            mx.eval(arrays((a, k)))
            t = time.perf_counter()
            r = f(*a, **k)
            mx.eval(arrays(r))
            cur["k_" + cat] += (time.perf_counter() - t) * 1e3
            return r

        return w

    tf_hc.hc_norm = fn_timed("hc_norm", tf_hc.hc_norm)
    tf_hc.hc_project = fn_timed("hc_project", tf_hc.hc_project)
    fn.qsa_rows = fn_timed("qsa", fn.qsa_rows)
    tfh._moe = fn_timed("moe", tfh._moe)
    inner = H._fused_steps

    def fused(self, *a, **k):
        state["in_fused"] = True
        try:
            return inner(self, *a, **k)
        finally:
            state["in_fused"] = False

    H._fused_steps = fused
    orig_draft = H.draft

    def draft(self, rows, heads, depths, first=None):
        if not state["on"]:
            return orig_draft(self, rows, heads, depths, first)
        depth = max(depths) if depths else 0
        if "vocab" not in res:
            res["vocab"] = type(self.vocab).__name__ if self.vocab else "full"
            print("draft readout:", res["vocab"], "engine:", fn.__file__, flush=True)
        cur.clear()
        if state["synced"]:
            mx.synchronize()
        t = time.perf_counter()
        r = orig_draft(self, rows, heads, depths, first)
        host = (time.perf_counter() - t) * 1e3
        if state["synced"]:
            mx.eval(arrays(r))
            data[depth]["total"].append((time.perf_counter() - t) * 1e3)
            for c, v in cur.items():
                data[depth][c].append(v)
        else:
            data[depth]["total"].append(host)
        return r

    H.draft = draft
    res: dict = {}
    prompts = [
        "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests. Do not stop early.",
        "Write a long, detailed essay about the history of the printing press and its effect on science. Do not stop early.",
    ]
    for name, synced in (("pass1_host", False), ("pass2_synced", True)):
        state["synced"] = synced
        data.clear()
        for p in prompts:
            n = 0
            state["on"] = False
            async for _ in engine.generate_stream(
                messages=[{"role": "user", "content": p}],
                max_tokens=tokens,
                temperature=0,
                enable_thinking=False,
            ):
                n += 1
                if n == 40:
                    state["on"] = True
            state["on"] = False
        res[name] = medians(data)
        print(name, json.dumps(res[name]), flush=True)
        if sum(v["n"] for v in res[name].values()) < 20:
            print("FAIL: too few draft calls", flush=True)
            return 2
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1], sys.argv[2], 600)))
