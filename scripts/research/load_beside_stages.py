"""B-558: in-process load stages and gaps of a running chat, with no server or external requests.

Run this same driver against each checkout's PYTHONPATH, under gpuq --quiet --priority -3.
HOME must be an isolated temporary directory. Both checkpoints must already exist locally.
The test intentionally needs two resident models: the chat and the incoming checkpoint.

    PYTHONPATH=CHECKOUT/python python load_beside_stages.py --active LOCAL_SMALL_MODEL \
        --loading LOCAL_INCOMING_MODEL --out stages.json --cache-state page-cached

The cache-state label is supplied by the operator; this driver never purges the host's page cache.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import json
import logging
import statistics
import threading
import time
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch


def _summary(times, start, end):
    gaps = [
        (b - a) * 1000
        for a, b in zip(times, times[1:], strict=False)
        if b >= start and a <= end
    ]
    return {
        "max_gap_ms": max(gaps, default=None),
        "median_gap_ms": statistics.median(gaps) if gaps else None,
        "gaps": len(gaps),
    }


async def run(args):
    import mlx.core as mx
    import mlx_lm.utils as lm_utils
    import mlx_vlm.utils as vlm_utils

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine

    settings.set_override("YUNSHU_APC_DISK", "0")
    settings.set_override("YUNSHU_SPEC_CALIBRATE", "0")
    active, loading = Engine(args.active), Engine(args.loading)
    stages, times, ids = [], [], []
    ready, finished = asyncio.Event(), asyncio.Event()
    stream_started, stream_finished = 0.0, 0.0

    def record(name, start):
        stages.append(
            {
                "name": name,
                "started": start,
                "ended": time.monotonic(),
                "thread": threading.current_thread().name,
            }
        )

    def wrap_sync(fn, name, *, engine=False):
        @functools.wraps(fn)
        def timed(*a, **kw):
            if engine and a[0] is not loading:
                return fn(*a, **kw)
            began = time.monotonic()
            try:
                return fn(*a, **kw)
            finally:
                record(name, began)

        return timed

    def wrap_async(fn, name):
        @functools.wraps(fn)
        async def timed(self, *a, **kw):
            if self is not loading:
                return await fn(self, *a, **kw)
            began = time.monotonic()
            try:
                return await fn(self, *a, **kw)
            finally:
                record(name, began)

        return timed

    async def stream():
        nonlocal stream_started, stream_finished
        stream_started = time.monotonic()
        try:
            async for out in active.generate_stream(
                messages=[
                    {
                        "role": "user",
                        "content": "Write a detailed story about a lighthouse keeper.",
                    }
                ],
                max_tokens=args.tokens,
                ignore_eos=True,
                temperature=0.0,
                seed=191,
            ):
                if out.error:
                    raise RuntimeError(out.error)
                if out.new_token_ids:
                    times.append(time.monotonic())
                    ids.extend(out.new_token_ids)
                    if len(ids) >= args.fire_after:
                        ready.set()
        finally:
            stream_finished = time.monotonic()
            finished.set()

    await active.start()
    task = asyncio.create_task(stream())
    try:
        wait_ready = asyncio.create_task(ready.wait())
        wait_finished = asyncio.create_task(finished.wait())
        try:
            done, _ = await asyncio.wait(
                {wait_ready, wait_finished}, return_when=asyncio.FIRST_COMPLETED
            )
            if wait_finished in done and not ready.is_set():
                await task
                raise RuntimeError("chat finished before the load could start")
        finally:
            for waiter in (wait_ready, wait_finished):
                waiter.cancel()
            await asyncio.gather(wait_ready, wait_finished, return_exceptions=True)
        with ExitStack() as patches:
            for name in (
                "prefetch_weights",
                "load",
                "_load_vision_model",
                "_finish_engine_load",
                "_build_memory_gate",
            ):
                patches.enter_context(
                    patch.object(
                        Engine,
                        name,
                        wrap_sync(getattr(Engine, name), name, engine=True),
                    )
                )
            for name in ("_load_probe", "_warm_prompt_prefill"):
                patches.enter_context(
                    patch.object(Engine, name, wrap_async(getattr(Engine, name), name))
                )
            for module, name in (
                (lm_utils, "load_tokenizer"),
                (vlm_utils, "load_processor"),
            ):
                patches.enter_context(
                    patch.object(module, name, wrap_sync(getattr(module, name), name))
                )
            began = time.monotonic()
            await loading.start()
            ended = time.monotonic()
        await task
        for row in stages:
            row["wall_ms"] = (row["ended"] - row["started"]) * 1000
            row["stream"] = _summary(times, row["started"], row["ended"])
            row["started"] -= began
            row["ended"] -= began
        report = {
            "active": Path(args.active).name,
            "loading": Path(args.loading).name,
            "cache_state": args.cache_state,
            "load_s": ended - began,
            "first_ttft_ms": (times[0] - stream_started) * 1000 if times else None,
            "stream_end_after_load_s": stream_finished - ended,
            "chunks_after_load": sum(t > ended for t in times),
            "stream": _summary(times, began, ended),
            "requested_max_tokens": args.tokens,
            "stream_finished_normally": True,  # report is emitted only after await task succeeds
            "token_count": len(ids),
            "token_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "peak_gb": mx.get_peak_memory() / (1 << 30),
            "stages": stages,
            "instrumented_stage_seconds": getattr(loading, "_load_stage_seconds", {}),
        }
        # max_tokens is a generation budget, not the count of IDs delivered by
        # output filtering. Completion here means the measured stream survived
        # the load and ended normally, with enough subsequent delivery to time.
        report["complete"] = bool(
            report["chunks_after_load"] >= 20 and len(ids) >= args.fire_after + 20
        )
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
        return 0 if report["complete"] else 1
    finally:
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await loading.stop()
        await active.stop()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--active", required=True)
    parser.add_argument("--loading", required=True)
    parser.add_argument("--tokens", type=int, default=4096)
    parser.add_argument("--fire-after", type=int, default=16)
    parser.add_argument(
        "--cache-state",
        choices=("cold", "page-cached", "uncontrolled"),
        default="uncontrolled",
    )
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    for name in ("active", "loading"):
        if not Path(getattr(args, name)).is_dir():
            parser.error(f"--{name} must be an existing local checkpoint directory")
    if args.fire_after < 2 or args.tokens < args.fire_after + 32:
        parser.error(
            "need at least two initial tokens and 32 tokens after the load starts"
        )
    logging.basicConfig(level=logging.INFO)
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
