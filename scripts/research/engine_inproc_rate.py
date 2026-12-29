#!/usr/bin/env python3
"""Plain (draft off) decode tok/s of the round driver in this process, no HTTP: runner.aiter_tokens, first token excluded.

--cprofile: also cProfile the MLX executor thread over one timed rep (host-side split of the driver step).
Exits nonzero when a rep ends short. Run through gpuq with --quiet.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SEED_IDS = [(i * 7919) % 100000 + 1000 for i in range(4096)]
PROMPT = "Write a long, detailed story about a lighthouse keeper and the sea. Keep going without stopping."


def rate(stamps: list[float], need: int) -> float:
    if len(stamps) < need or stamps[-1] <= stamps[0]:
        raise RuntimeError(f"short rep: {len(stamps)} tokens")
    return (len(stamps) - 1) / (stamps[-1] - stamps[0])


async def go(a) -> dict:
    if a.tree:
        # the tree under test (another worktree of this repo): its python/ first on the path
        sys.path.insert(0, str(Path(a.tree).resolve() / "python"))
    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", "off")
    if a.probe:
        import plain_probe_patches

        plain_probe_patches.apply(a.probe)
    engine = Engine(a.model, EngineConfig())
    await engine.start()
    runner = engine._batch_runner
    # the same synthetic ids as plain_stock_split (``--ctx`` tokens), so every arm reads one context
    ids = (
        SEED_IDS[: a.ctx]
        if a.ctx
        else [
            int(i) for i in engine._tokenizer.encode(PROMPT, add_special_tokens=False)
        ]
    )

    async def one() -> float:
        stamps = []
        from yunshu_engine.batch_runner import TokenMaskProcessor

        # end-of-turn ids masked (a static mask: the row stays pipelinable), so a changed greedy path cannot end a rep early
        no_eos = TokenMaskProcessor(
            eos_ids=list(engine._get_eos_ids()),
            suppress=None,
            min_tokens=0,
            ignore_eos=True,
            top_n_sigma=0.0,
        )
        async for _ in runner.aiter_tokens(
            ids,
            max_tokens=a.tokens,
            temperature=0.0,
            logits_processors=[no_eos],
            cancel_event=threading.Event(),
        ):
            stamps.append(time.perf_counter())
        return rate(stamps, a.tokens // 2)

    cap: dict = {}
    if a.window:
        # GPU busy / idle per decode step over steps 20..60 of the first request, from the interposer
        from metalrt_step_profile import DYLIB, Tracer

        wtr = Tracer(DYLIB)
        wdriver = runner.driver
        winner = wdriver._decode_step
        wcalls = [0]

        def windowed():
            wcalls[0] += 1
            if wcalls[0] == 20:
                wtr.begin()
            out = winner()
            if wcalls[0] == 60:
                t = wtr.end()
                n = 41
                cap["window"] = {
                    "steps": n,
                    "cbs_step": round(t["cbs"] / n, 1),
                    "dispatches_step": round(t["dispatches"] / n, 1),
                    "busy_ms": round(t["busy_union_ms"] / n, 3),
                    "idle_ms": round(t["idle_between_cb_ms"] / n, 3),
                    "first_to_last_ms": round(t["first_to_last_ms"] / n, 3),
                    "commit_cpu_ms": round(t["commit_cpu_ms"] / n, 3),
                }
            return out

        wdriver._decode_step = windowed
    if a.capture:
        from metalrt_step_profile import DYLIB, Tracer
        from plain_stock_split import class_table

        tr = Tracer(DYLIB)
        driver = runner.driver
        orig = driver._decode_step
        calls = [0]

        import mlx.core as mx

        taken: list[tuple[int, dict, dict]] = []

        def wrapped():
            # two synchronized single-step captures (calls 40 and 50); the dispatch counts must agree
            calls[0] += 1
            hit = calls[0] in (40, 50) and len(taken) < 2
            if hit:
                mx.synchronize()
                tr.cap_begin()
            out = orig()
            if hit:
                mx.synchronize()
                n = tr.cap_end()
                if n == 0:
                    raise RuntimeError("capture recorded zero dispatches")
                prof = tr.profile(60)
                taken.append((n, prof, class_table(prof)))
                if len(taken) == 2:
                    if abs(taken[0][0] - taken[1][0]) > 2:
                        raise RuntimeError(
                            f"unstable capture {taken[0][0]} {taken[1][0]}"
                        )
                    cap.update(
                        dispatches=taken[1][0],
                        dispatches_all=[t[0] for t in taken],
                        per_kernel=taken[1][1],
                        classes=taken[1][2],
                    )
            return out

        driver._decode_step = wrapped
    step_census: dict[str, int] = {}
    if a.probe:
        import plain_probe_patches as pp

        driver = runner.driver
        inner = driver._decode_step
        seen = [0]
        before: dict[str, int] = {}

        def census_step():
            seen[0] += 1
            if seen[0] == 30:
                before.update(pp.CENSUS)
            out = inner()
            if seen[0] == 30:
                step_census.update(
                    {
                        k: v - before.get(k, 0)
                        for k, v in pp.CENSUS.items()
                        if v - before.get(k, 0)
                    }
                )
            return out

        driver._decode_step = census_step
    host: dict[str, float] = {}
    if a.hosttime:
        import mlx.core as mx

        driver = runner.driver

        def timed(name, fn):
            def w(*x, **k):
                t = time.perf_counter()
                try:
                    return fn(*x, **k)
                finally:
                    host[name] = host.get(name, 0.0) + time.perf_counter() - t

            return w

        driver._forward = timed("forward_build", driver._forward)
        driver._draw = timed("draw_build", driver._draw)
        driver._decode_step = timed("decode_step", driver._decode_step)
        mx.async_eval = timed("async_eval", mx.async_eval)
    await one()
    host.clear()
    rates = [await one() for _ in range(a.reps)]
    if a.capture and not cap:
        raise RuntimeError("no capture taken")
    out = {
        "model": a.model,
        "probe": a.probe,
        "decode_step_census": step_census,
        "census": __import__("plain_probe_patches").CENSUS if a.probe else {},
        "tok_s_all": rates,
        "tok_s_med": statistics.median(rates),
        "host_ms_per_step": {
            k: round(v * 1e3 / (a.reps * (a.tokens - 1)), 3) for k, v in host.items()
        },
        **cap,
    }
    if a.cprofile:
        import cProfile
        import pstats

        prof = cProfile.Profile()
        # the driver loop runs on the MLX thread: enable/disable the profiler there around one rep
        started = threading.Event()

        def on():
            prof.enable()
            started.set()

        def off():
            prof.disable()

        await engine.run_on_mlx(on)
        await one()
        await engine.run_on_mlx(off)
        with open(a.out + ".prof.txt", "w") as f:
            pstats.Stats(prof, stream=f).sort_stats("tottime").print_stats(45)
    await engine.stop()
    return out


def main() -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(name)s: %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--tree", help="repo tree whose python/ is imported (default: this one)"
    )
    ap.add_argument(
        "--capture", action="store_true", help="interposer: one driver step's kernels"
    )
    ap.add_argument(
        "--ctx",
        type=int,
        default=512,
        help="synthetic prompt ids (0: the lighthouse prompt)",
    )
    ap.add_argument(
        "--hosttime",
        action="store_true",
        help="per-step host ms: forward build, draw build, async_eval",
    )
    ap.add_argument(
        "--window",
        action="store_true",
        help="interposer: GPU busy/idle per decode step",
    )
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--probe", nargs="*", default=[], help="plain_probe_patches names")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--cprofile", action="store_true", help="write OUT.prof.txt")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    res = asyncio.run(go(a))
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
