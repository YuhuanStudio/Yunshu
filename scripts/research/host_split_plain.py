"""Same-thread bracket timers of one plain decode step (no cProfile): where the host time of ``RoundDriver._decode_step`` goes.

Run only through gpuq (loads the real engine). Each segment is timed with perf_counter (wall) and thread_time (CPU of the
MLX thread), so blocked GPU waits show as wall - cpu. Segments (inclusive; ``eval`` calls nest inside the others):
  step          the whole _decode_step
  forward       FlashNextBatch.forward (graph build + the async_eval in _prepare)
  commit        FlashNextBatch.commit_window
  async_eval / eval   every mx.async_eval / mx.eval call made from inside a step (own call time)

    python scripts/research/host_split_plain.py --src <worktree or snapshot root> --model <dir> --out <json>
"""

from __future__ import annotations

import argparse
import asyncio
import cProfile
import json
import os
import pstats
import sys
import time
from pathlib import Path

WARM_STEPS = 6


class Seg:
    """Accumulates wall and cpu seconds and a call count for one segment."""

    def __init__(self) -> None:
        self.wall = 0.0
        self.cpu = 0.0
        self.calls = 0

    def add(self, w: float, c: float) -> None:
        self.wall += w
        self.cpu += c
        self.calls += 1

    def per_step(self, steps: int) -> dict:
        n = max(1, steps)
        return {
            "wall_us": round(self.wall / n * 1e6, 1),
            "cpu_us": round(self.cpu / n * 1e6, 1),
            "calls": round(self.calls / n, 2),
        }


def timed(seg: Seg, fn, gate):
    """``fn`` wrapped so each call adds to ``seg`` while ``gate()`` is true."""

    def wrapper(*a, **k):
        if not gate():
            return fn(*a, **k)
        w0, c0 = time.perf_counter(), time.thread_time()
        try:
            return fn(*a, **k)
        finally:
            seg.add(time.perf_counter() - w0, time.thread_time() - c0)

    return wrapper


def summarize(segs: dict[str, Seg], steps: int) -> dict:
    return {name: seg.per_step(steps) for name, seg in segs.items()}


async def main(args) -> int:
    sys.path.insert(0, str(Path(args.src) / "python"))
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4.flashnext import FlashNextBatch
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver.driver import RoundDriver
    from yunshu_engine.types import EngineConfig
    from yunshu_verify.refequiv import worker

    settings.set_override("YUNSHU_DRAFT", "off")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(args.model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    tok = worker.tokenizer_of(engine)

    state = {"i": 0, "on": False, "in_step": False}
    segs = {n: Seg() for n in ("step", "forward", "commit", "async_eval", "eval")}

    def gate() -> bool:
        return state["on"] and state["in_step"]

    mx.async_eval = timed(segs["async_eval"], mx.async_eval, gate)
    mx.eval = timed(segs["eval"], mx.eval, gate)
    FlashNextBatch.forward = timed(segs["forward"], FlashNextBatch.forward, gate)
    FlashNextBatch.commit_window = timed(
        segs["commit"], FlashNextBatch.commit_window, gate
    )
    step = RoundDriver._decode_step
    prof = (
        cProfile.Profile()
    )  # default wall clock: the MLX thread is the only busy thread in the step

    def decode(driver):
        state["i"] += 1
        if state["i"] <= WARM_STEPS or not state["on"]:
            return step(driver)
        state["in_step"] = True
        prof_on = args.profile_steps and 100 <= state["i"] < 100 + args.profile_steps
        if prof_on:
            prof.enable()
        w0, c0 = time.perf_counter(), time.thread_time()
        try:
            return step(driver)
        finally:
            if prof_on:
                prof.disable()
            else:
                segs["step"].add(time.perf_counter() - w0, time.thread_time() - c0)
            state["in_step"] = False

    RoundDriver._decode_step = decode

    texts: list[str] = []
    ids: list[int] = []

    async def go(max_tokens: int) -> int:
        n = 0
        async for chunk in engine.generate_stream(
            messages=[
                {
                    "role": "user",
                    "content": worker.prompt_of(tok, args.ctx)
                    + "\nContinue the story at length.",
                }
            ],
            max_tokens=max_tokens,
            temperature=0,
            enable_thinking=False,
        ):
            n += 1
            ids.extend(int(t) for t in chunk.new_token_ids)
            texts.append(chunk.new_text)
        return n

    if args.eager_segments:
        from yunshu_engine.arch.qwen4 import flashnext

        flashnext._segment = lambda key, factory, a, counts: (
            flashnext._SEGMENTS.setdefault(key, ["eager", factory()])[1](*a)
        )
    await go(24)
    texts.clear()
    ids.clear()
    state["i"], state["on"] = 0, True
    wall0 = time.perf_counter()
    produced = await go(args.tokens)
    wall = time.perf_counter() - wall0
    steps = segs["step"].calls  # profiled steps are not counted here
    out = {
        "src": args.src,
        "tokens": produced,
        "steps": steps,
        "text_sha": __import__("hashlib")
        .sha256("".join(texts).encode())
        .hexdigest()[:16],
        "ids_sha": __import__("hashlib").sha256(repr(ids).encode()).hexdigest()[:16],
        "n_ids": len(ids),
        "ids": ids,
        "wall_ms_per_token": round(wall * 1e3 / max(1, produced), 3),
        "per_step": summarize(segs, steps),
    }
    from yunshu_engine.arch.qwen4.kernels import omlx_decode

    out["omlx_counters"] = omlx_decode.COUNTERS.line()
    if args.profile_steps:
        rows = []
        for (fn, line, name), (_cc, nc, tt, ct, _c) in pstats.Stats(prof).stats.items():  # type: ignore[attr-defined]
            rows.append(
                {
                    "fn": f"{os.path.basename(fn)}:{line}:{name}",
                    "calls": nc / args.profile_steps,
                    "own_us": tt / args.profile_steps * 1e6,
                    "cum_us": ct / args.profile_steps * 1e6,
                }
            )
        out["top_own"] = sorted(rows, key=lambda r: -r["own_us"])[:45]
        out["top_cum"] = sorted(rows, key=lambda r: -r["cum_us"])[:45]
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out))
    if not ids:
        print("FAIL: no token ids captured (identity unverifiable)", file=sys.stderr)
        return 1
    if steps < args.tokens // 2 - args.profile_steps:
        print("FAIL: too few measured steps", file=sys.stderr)
        return 1
    print("complete")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--tokens", type=int, default=400)
    ap.add_argument("--profile-steps", type=int, default=0)
    ap.add_argument("--eager-segments", action="store_true")
    ap.add_argument("--out", required=True)
    sys.exit(asyncio.run(main(ap.parse_args())))
