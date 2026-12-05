"""Metal dispatches of one plain decode step of the Qwen4 target, by path (GPU; submit through gpuq with the interposer loaded).

    DYLD_INSERT_LIBRARIES=.../libmetalrt_trace2.dylib python fn_step_dispatches.py --model DIR --out OUT.json

Counts the dispatches (interposer ``metalrt_cap_begin`` / ``metalrt_cap_end``) of one synchronous one-token step on a warm cache:
``flashnext`` is the Flash-Next layer's fused chain (``chain_forward`` + readout), ``stock`` is the checkpoint's own
``language_model(tokens, cache=...)`` decode (the path oMLX serves, with the same optimized kernels installed), each followed by
the argmax. The step is evaluated whole (no per-layer async_eval), so the count is the step's, independent of pipelining.
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import statistics
from pathlib import Path


def count(lib, fn, repeats: int, sync) -> list[int]:
    out = []
    for _ in range(repeats):
        sync()
        lib.metalrt_cap_begin()
        fn()
        sync()
        out.append(int(lib.metalrt_cap_end()))
    return out


async def run(args) -> int:
    import mlx.core as mx

    from yunshu_engine import gpu_window, settings
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    print("mlx", mx.__version__, mx.__file__, flush=True)
    lib = gpu_window._lib()
    if lib is None or not hasattr(lib, "metalrt_cap_end"):
        raise SystemExit("start with DYLD_INSERT_LIBRARIES=libmetalrt_trace2.dylib")
    lib.metalrt_cap_end.restype = ctypes.c_int
    settings.set_override("YUNSHU_DRAFT", "off")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    engine = Engine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    lm = engine._model.language_model
    tok = engine._processor.tokenizer
    ids = tok.encode("The lighthouse stood at the edge of the cliff. " * 40)[:512]
    cache = lm.make_cache()
    out = lm(mx.array(ids, dtype=mx.int32)[None], cache=cache)
    mx.eval(out.logits if hasattr(out, "logits") else out, *fn.cache_arrays(cache))
    token = mx.array([[ids[-1]]], dtype=mx.int32)
    res: dict = {}

    def stock():
        o = lm(token, cache=cache)
        lg = o.logits if hasattr(o, "logits") else o
        mx.eval(mx.argmax(lg[:, -1], axis=-1))

    def flashnext():
        def go():
            ((hidden, _, txn),) = fn.chain_forward(lm, [token], [cache], None)
            lg = fn.head_logits(lm, hidden[0])
            mx.eval(mx.argmax(lg, axis=-1))
            txn.commit(1)

        return go

    def pipelined(step_fn, n: int) -> float:
        """ms per token of n pipelined decode steps (the next step's graph is built while this one runs, one sync at the end)."""
        import time

        mx.synchronize()
        t = time.perf_counter()
        tok = token
        for _ in range(n):
            tok = step_fn(tok)
            mx.async_eval(tok)
        mx.eval(tok)
        return (time.perf_counter() - t) * 1e3 / n

    def stock_step(tok):
        o = lm(tok, cache=cache)
        lg = o.logits if hasattr(o, "logits") else o
        return mx.argmax(lg[:, -1], axis=-1)[:, None].astype(mx.int32)

    def fn_step(tok):
        ((hidden, _, txn),) = fn.chain_forward(lm, [tok], [cache], None)
        txn.commit(1)
        return mx.argmax(fn.head_logits(lm, hidden[0]), axis=-1)[:, None].astype(
            mx.int32
        )

    for _ in range(3):
        for name, sf in (("stock", stock_step), ("flashnext", fn_step)):
            pipelined(sf, 10)
            res.setdefault("pipelined_ms_per_token", {}).setdefault(name, []).append(
                pipelined(sf, 100)
            )
    print("pipelined ms/token", res["pipelined_ms_per_token"], flush=True)
    for name, f in (
        ("stock", stock),
        ("flashnext", flashnext()),
    ):
        count(lib, f, 2, mx.synchronize)  # warm up (kernel compile, shapes)
        n = count(lib, f, args.repeats, mx.synchronize)
        res[name] = {"dispatches": n, "median": statistics.median(n)}
        print(name, res[name], flush=True)
    if not all(res[k]["median"] > 0 for k in ("stock", "flashnext")):
        print("no dispatches counted", flush=True)
        return 2
    args.out.write_text(json.dumps(res, indent=1))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    return asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    raise SystemExit(main())
