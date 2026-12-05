"""Host and step time of the Flash-Next / Qwen4 decode step at R concurrent rows, with a cProfile ranking (GPU; submit through gpuq).

    python fn_rows_profile.py --model DIR --rows 1 4 --draft off|mtp --out OUT.json

Per row count: R different greedy prompts decode side by side; the middle window of the run is timed: ``fwd_ms`` (the
``FlashNextBatch.forward`` graph build on the host), ``step_ms`` (the whole ``RoundDriver._decode_step``), the time spent
inside ``mx.async_eval`` per step, and tokens per step. A second pass under cProfile ranks the Python functions by self time
per step, so the part of the step that grows with R (per-row loops of the mixers) shows next to the part that does not.
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import json
import pstats
import statistics
import time
from pathlib import Path

PROMPTS = [
    "Write a long, detailed essay about the history of the printing press and its effect on science.",
    "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests.",
    "Solve step by step: find all real x with x^4 - 10x^3 + 35x^2 - 50x + 24 = 0 and prove the sums of roots with Vieta.",
    "Explain in detail how a transformer language model is trained and served on a single laptop.",
    "Describe the economic history of the spice trade in the Indian Ocean in detail.",
    "Write a Rust program that parses a CSV file, aggregates columns and prints a table, with tests.",
    "Derive the Black-Scholes formula step by step and explain each assumption.",
    "Tell a long story about a lighthouse keeper who discovers a message in a bottle.",
]


def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else 0.0


def top_rows(stats: pstats.Stats, steps: int, n: int = 30) -> list[dict]:
    rows = []
    for (f, line, name), (_cc, nc, tt, ct, _) in stats.stats.items():  # type: ignore[attr-defined]
        rows.append(
            {
                "fn": f"{Path(f).name}:{line}:{name}",
                "calls_per_step": round(nc / steps, 2),
                "self_ms_per_step": round(tt * 1e3 / steps, 3),
                "cum_ms_per_step": round(ct * 1e3 / steps, 3),
            }
        )
    rows.sort(key=lambda r: -r["self_ms_per_step"])
    return rows[:n]


async def run(args) -> int:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver import driver as drv
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", args.draft)
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    S: dict = {
        "mode": "off",
        "fwd": [],
        "step": [],
        "ae": [],
        "prof": cProfile.Profile(),
        "toks": 0,
        "starts": [],
        "sleep": 0.0,
    }
    ofwd, ostep, oae = (
        fn.FlashNextBatch.forward,
        drv.RoundDriver._decode_step,
        mx.async_eval,
    )

    def fwd(self, lens, tokens):
        if S["mode"] == "off":
            return ofwd(self, lens, tokens)
        t = time.perf_counter()
        if S.get("sleep"):
            time.sleep(
                S["sleep"] / 1e3
            )  # host-critical-path probe: extra host time per step
        out = ofwd(self, lens, tokens)
        S["fwd"].append((time.perf_counter() - t) * 1e3)
        return out

    def step(self):
        if S["mode"] == "off":
            return ostep(self)
        t = time.perf_counter()
        S["starts"].append(t)
        if S["mode"] == "prof":
            S["prof"].enable()
        try:
            return ostep(self)
        finally:
            if S["mode"] == "prof":
                S["prof"].disable()
            S["step"].append((time.perf_counter() - t) * 1e3)

    def ae(*a, **k):
        if S["mode"] != "time":
            return oae(*a, **k)
        t = time.perf_counter()
        r = oae(*a, **k)
        S["ae"].append((time.perf_counter() - t) * 1e3)
        return r

    mx.async_eval = ae
    S["seg"] = {}

    def timed(owner, name, label):
        orig = getattr(owner, name)

        def wrapped(*a, **k):
            if S["mode"] != "time":
                return orig(*a, **k)
            t = time.perf_counter()
            try:
                return orig(*a, **k)
            finally:
                S["seg"][label] = (
                    S["seg"].get(label, 0.0) + (time.perf_counter() - t) * 1e3
                )

        setattr(owner, name, wrapped)

    from mlx_vlm.speculative import cache_state

    timed(cache_state.SpeculativeCacheTransaction, "commit", "txn_commit")
    timed(fn, "qsa_rows", "qsa_rows")
    timed(fn, "_prepare", "prepare")
    fn.FlashNextBatch.forward, drv.RoundDriver._decode_step = fwd, step
    tok = engine._processor.tokenizer
    out: dict = {}

    async def one(prompt: str, rows: int, mode: str, window: int, started: list) -> int:
        n = 0
        async for _ in engine.generate_stream(
            messages=[{"role": "user", "content": prompt + " Do not stop early."}],
            max_tokens=args.tokens,
            temperature=0,
            enable_thinking=False,
        ):
            n += 1
            if n == 60 and not started:
                started.append(1)
                S["mode"] = mode
                for k in ("fwd", "step", "ae"):
                    S[k].clear()
                S["seg"].clear()
                S["starts"].clear()
                S["toks"] = 0
            if S["mode"] != "off":
                S["toks"] += 1
                if len(S["step"]) >= window:
                    S["mode"] = "off"
        return n

    async def go(rows: int, mode: str, window: int) -> None:
        started: list = []
        await asyncio.gather(
            *[one(PROMPTS[i], rows, mode, window, started) for i in range(rows)]
        )

    del tok
    await go(1, "off", 0)
    for rows in args.rows:
        for sl in args.sleep_ms:
            S["sleep"] = sl
            await go(rows, "time", 150)
            st = S["starts"]
            wall = (st[-1] - st[0]) / max(len(st) - 1, 1) * 1e3 if len(st) > 1 else 0
            tps = S["toks"] / max(len(S["step"]), 1)
            print(
                f"SLEEP rows={rows} sleep_ms={sl} wall_ms_per_step={wall:.3f} "
                f"tok_s={tps / wall * 1e3 if wall else 0:.1f} step_ms={mean(S['step']):.3f}",
                flush=True,
            )
            out[f"sleep_{rows}_{sl}"] = {"wall_ms": wall, "step_ms": mean(S["step"])}
        S["sleep"] = 0.0
        await go(rows, "time", 150)
        steps = max(len(S["step"]), 1)
        out[str(rows)] = {
            "fwd_ms": mean(S["fwd"]),
            "step_ms": mean(S["step"]),
            "async_eval_ms_per_step": sum(S["ae"]) / steps,
            "tokens_per_step": S["toks"] / steps,
            "segments_ms_per_step": {
                k: round(v / steps, 3) for k, v in S["seg"].items()
            },
            "steps": steps,
        }
        S["prof"] = cProfile.Profile()
        await go(rows, "prof", 150)
        steps = max(len(S["step"]), 1)
        out[str(rows)]["top_self"] = top_rows(pstats.Stats(S["prof"]), steps)
        out[str(rows)]["profiled_step_ms"] = mean(S["step"])
        print(
            f"rows {rows}: "
            + json.dumps(
                {
                    k: round(v, 3) if isinstance(v, float) else v
                    for k, v in out[str(rows)].items()
                    if k not in ("top_self",)
                }
            ),
            flush=True,
        )
    args.out.write_text(json.dumps(out, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--rows", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--draft", default="off")
    ap.add_argument("--sleep-ms", type=float, nargs="*", default=[0.0, 1.0, 2.0])
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--out", type=Path, required=True)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
