"""Per-category synchronous cost of one Qwen4 MTP verify window by width (GPU; submit through gpuq).

    python mtp_width_cost.py MODEL OUT.json [--tokens 600]

Runs a greedy MTP request through the engine in process, wraps ``chain_forward`` (the verify window dispatch) and, in a
second pass, each layer-loop category (HC norm, HC project, QSA / GDN mixers, PLE, MoE) with eval-synced timers, and
buckets the medians by the window's total width. Pass 1 times only the whole window (pipelined inside, synced around);
pass 2 gives the breakdown (the syncs inflate the total, so read pass 2 as shares). Fails closed: no window of width 2..4
seen, or a pass with fewer than 20 windows, exits nonzero.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import sys
import time
from collections import defaultdict


class Buckets:
    """Samples (ms) per (width, category); ``medians`` gives the per-width table."""

    def __init__(self) -> None:
        self.data: dict[int, dict[str, list[float]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.cur: dict[str, float] = defaultdict(float)

    def add_cat(self, cat: str, ms: float) -> None:
        self.cur[cat] += ms

    def close_window(self, width: int, total_ms: float) -> None:
        self.data[width]["total"].append(total_ms)
        for cat, ms in self.cur.items():
            self.data[width][cat].append(ms)
        self.cur = defaultdict(float)

    def medians(self) -> dict[int, dict]:
        out = {}
        for w, cats in sorted(self.data.items()):
            row = {c: round(statistics.median(v), 3) for c, v in cats.items()}
            row["n"] = len(cats["total"])
            out[w] = row
        return out


async def main(model: str, out: str, tokens: int, block: int = 0) -> int:
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import hc as tf_hc
    from yunshu_engine.blocks import mlp as blocks_mlp
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", "mtp")
    if block:
        settings.set_override("YUNSHU_MTP_BLOCK_SIZE", block)
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    B = Buckets()
    state = {"cats": False, "on": False}

    def timed(cat, f):
        def w(*a, **k):
            if not state["on"] or not state["cats"]:
                return f(*a, **k)
            mx.eval([x for _, x in tree_flatten((a, k)) if isinstance(x, mx.array)])
            t = time.perf_counter()
            r = f(*a, **k)
            mx.eval([x for _, x in tree_flatten(r) if isinstance(x, mx.array)])
            B.add_cat(cat, (time.perf_counter() - t) * 1e3)
            return r

        return w

    tf_hc.hc_norm = timed("hc_norm", tf_hc.hc_norm)
    tf_hc.hc_project = timed("hc_project", tf_hc.hc_project)
    fn.qsa_rows = timed("qsa", fn.qsa_rows)
    ql = fn.qwen4_first_module("language")
    fwd = ql._QWEN4_BATCH_INVARIANT_FORWARD
    for name, cat in (
        ("_gated_delta_rows", "gdn"),
        ("_gated_delta", "gdn"),
        ("_ple", "ple"),
    ):
        if hasattr(fwd, name):
            setattr(fwd, name, timed(cat, getattr(fwd, name)))
    for cls in (blocks_mlp.RoutedMoE, blocks_mlp.DenseMLP):
        for name in ("fused", "verified"):
            setattr(cls, name, _method_timed(cls, name, timed, "moe"))
    orig = fn.chain_forward

    def chain(lm, toks, caches, *a, **k):
        if not state["on"]:
            return orig(lm, toks, caches, *a, **k)
        width = sum(int(t.shape[1]) for t in toks)
        mx.synchronize()
        B.cur.clear()
        t = time.perf_counter()
        r = orig(lm, toks, caches, *a, **k)
        mx.eval([h for got in r for h in (got[0],)])
        B.close_window(width, (time.perf_counter() - t) * 1e3)
        return r

    fn.chain_forward = chain
    res = {}
    prompts = [
        "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests. Do not stop early.",
        "Write a long, detailed essay about the history of the printing press and its effect on science. Do not stop early.",
    ]
    for name, cats in (("pass1", False), ("pass2", True)):
        state["cats"] = cats
        B.data.clear()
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
        res[name] = B.medians()
        print(name, json.dumps(res[name]), flush=True)
        total = sum(v["n"] for v in res[name].values())
        if total < 20 or not any(w in res[name] for w in (2, 3, 4)):
            print("FAIL: too few windows", flush=True)
            return 2
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    return 0


def _method_timed(cls, name, timed, cat):
    f = getattr(cls, name)
    inner = timed(cat, lambda self, *a, **k: f(self, *a, **k))
    return lambda self, *a, **k: inner(self, *a, **k)


if __name__ == "__main__":
    toks = 600
    sys.exit(
        asyncio.run(
            main(
                sys.argv[1],
                sys.argv[2],
                toks,
                int(sys.argv[3]) if len(sys.argv) > 3 else 0,
            )
        )
    )
