"""Where the first request after a model load waits (B-556; laptop through m3run, or under gpuq).

    first_round_probe.py MODEL_DIR [--engines 2] [--asks 3]

In one process: loads the engine, asks the same prompt ``--asks`` times, stops it, and does it again with a second engine.
Every evaluation longer than ``SLOW_S`` is printed with the repository functions on the stack and the Metal kernels first
built since the last one, so a wait is tied to what was new in it. Run it twice to see what a new process pays again.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import os
import subprocess
import sys
import threading
import time

SLOW_S = 0.3
NEW_KERNELS: list[str] = []


def where(frame, limit: int = 4) -> str:
    """The innermost repository functions of a stack."""
    names: list[str] = []
    while frame is not None and len(names) < limit:
        path = frame.f_code.co_filename
        if "yunshu_" in path or "mlx_vlm" in path or "mlx_lm" in path:
            names.append(f"{os.path.basename(path)}:{frame.f_code.co_name}")
        frame = frame.f_back
    return " < ".join(names)


def watched(name: str, call, slow: float = SLOW_S, out=print):
    """``call`` timed: a slow one prints its duration, where it was called from and the kernels new since."""

    def run(*args, **kwargs):
        start = time.perf_counter()
        try:
            return call(*args, **kwargs)
        finally:
            took = time.perf_counter() - start
            if took >= slow:
                out(f"  SLOW {name} {took:.2f}s at {where(sys._getframe(1))}")

    return run


class Sampler:
    """Every 20 ms, the innermost repository functions of each thread; ``report`` prints where the time was."""

    def __init__(self):
        self.seen: collections.Counter = collections.Counter()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        me = threading.get_ident()
        while not self.stop.wait(0.02):
            keys = set()
            for ident, frame in list(sys._current_frames().items()):
                key = where(frame, 3)
                if ident != me and key and not key.startswith("first_round_probe"):
                    keys.add(key)
            self.seen.update(keys)

    def report(self, out=print, top: int = 14) -> None:
        self.stop.set()
        self.thread.join()
        for key, n in self.seen.most_common(top):
            out(f"    {n * 0.02:6.2f}s {key}")


def install(mx) -> None:
    for name in ("eval", "async_eval", "synchronize"):
        setattr(mx, name, watched(name, getattr(mx, name)))
    mx.array.item = watched("item", mx.array.item)
    build = mx.fast.metal_kernel

    def metal_kernel(*args, **kwargs):
        NEW_KERNELS.append(kwargs.get("name") or args[0])
        return build(*args, **kwargs)

    mx.fast.metal_kernel = metal_kernel


async def run(model: str, engines: int, asks: int) -> None:
    from yunshu_engine.engine import Engine

    for e in range(engines):
        start = time.perf_counter()
        sampler = Sampler()
        engine = Engine(model)
        await engine.start()
        print(f"engine {e}: start {time.perf_counter() - start:.2f}s", flush=True)
        sampler.report()
        print(f"    kernels built at load: {len(NEW_KERNELS)}", flush=True)
        NEW_KERNELS.clear()

        async def ask(text: str, **kw):
            await engine.generate(
                messages=[{"role": "user", "content": text}],
                max_tokens=24,
                enable_thinking=False,
                ignore_eos=True,
                **{"temperature": 0.0, **kw},
            )

        short = "alpha beta gamma. " * 6
        kinds = {
            "short": [ask(short) for _ in range(1)],
            "long prompt": [ask("delta epsilon zeta. " * 700)],
            "four at once": [ask(f"{i} " + short) for i in range(4)],
            "sampled": [ask(short, temperature=0.8, top_p=0.9)],
        }
        for i in range(asks):
            for name, calls in kinds.items() if i == 0 else [("short", [ask(short)])]:
                start = time.perf_counter()
                await asyncio.gather(*calls)
                print(
                    f"engine {e}: ask {i} {name} {time.perf_counter() - start:.2f}s"
                    f" first-built kernels {len(NEW_KERNELS)}: {sorted(set(NEW_KERNELS))}",
                    flush=True,
                )
                NEW_KERNELS.clear()
        await engine.stop()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("model")
    ap.add_argument("--engines", type=int, default=2)
    ap.add_argument("--asks", type=int, default=3)
    ap.add_argument(
        "--processes", type=int, default=1, help="run that many new processes in a row"
    )
    args = ap.parse_args(argv)
    if not os.path.isdir(args.model):  # a name under the synced small models
        args.model = os.path.join(os.environ.get("M3_MODELS", ""), args.model)
    if args.processes > 1:
        for p in range(args.processes):
            print(f"== process {p + 1}", flush=True)
            cmd = [sys.executable, __file__, args.model]
            cmd += ["--engines", str(args.engines), "--asks", str(args.asks)]
            subprocess.run(cmd, check=True)
        return 0
    import mlx.core as mx

    install(mx)
    print(f"device: {mx.device_info().get('device_name')}", flush=True)
    asyncio.run(run(args.model, args.engines, args.asks))
    return 0


if __name__ == "__main__":
    sys.exit(main())
