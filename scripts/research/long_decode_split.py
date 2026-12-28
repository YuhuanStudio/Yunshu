"""Synchronous per-category GPU time of one Qwen4 decode step at short and long context (run only through gpuq).

Each category wrapper drains the stream, times the call and evaluates its result, so a category's time is its own GPU
time plus a constant per-call sync cost: compare a category between contexts (the constant cancels), not against the
pipelined step. Categories nest (``qsa_total`` holds the others inside it). The draft arm (off|mtp) is a build-time
choice, so one arm runs per process; the prompt is trimmed to the context's token count, the prefix cache is given
room to serve the second pass from the first, and a heartbeat prints while a long prefill runs.
"""

import asyncio
import json
import random
import sys
import threading
import time

WARM_STEPS = 3


def heartbeat(stop: threading.Event, label: str) -> threading.Thread:
    """Prints elapsed seconds every 30 s so a long silent prefill never looks stalled."""
    t0 = time.perf_counter()

    def loop():
        while not stop.wait(30.0):
            print(f"{label} … {time.perf_counter() - t0:.0f} s", flush=True)

    th = threading.Thread(target=loop, daemon=True)
    th.start()
    return th


class Cat:
    """Accumulates seconds and calls of one category."""

    def __init__(self) -> None:
        self.s = 0.0
        self.n = 0

    def add(self, dt: float) -> None:
        self.s += dt
        self.n += 1


def timed_sync(cat: Cat, fn, gate, sync, ready, prep=None):
    """``fn`` wrapped: when ``gate()``, ``prep(args)`` (evaluates the call's array arguments, so the timed span is the
    call alone), ``sync()``, then time the call and ``ready(result)`` (an eval) into ``cat``."""

    def wrapper(*a, **k):
        if not gate():
            return fn(*a, **k)
        if prep is not None:
            prep(a)
        sync()
        t = time.perf_counter()
        out = fn(*a, **k)
        ready(out)
        cat.add(time.perf_counter() - t)
        return out

    return wrapper


def median(values: list) -> float:
    s = sorted(values)
    return s[len(s) // 2] if s else 0.0


def summarize(steps: list[dict]) -> dict:
    """Median over steps of each category's per-step (ms, calls)."""
    keys = sorted({k for st in steps for k in st})
    return {
        k: {
            "ms": round(median([st[k][0] * 1e3 for st in steps if k in st]), 3),
            "calls": median([st[k][1] for st in steps if k in st]),
        }
        for k in keys
    }


def replay_us(
    select, captured: list, layers: int, reps: int, evaluate, clock=time.perf_counter
) -> float:
    """Median microseconds per layer of ``select(*args)`` over the last ``layers`` captured argument tuples, all evaluated together."""
    use = captured[-layers:]
    times = []
    for _ in range(reps):
        t = clock()
        evaluate([select(*a) for a in use])
        times.append(clock() - t)
    return round(median(times) / len(use) * 1e6, 1)


def top_byte_share(values) -> float:
    """Share of the most populated bin of the top 8 bits of the order key of fp32 ``values`` (numpy): the histogram pass 1 contention."""
    import numpy as np

    u = np.asarray(values, dtype=np.float32).view(np.uint32)
    key = np.where(u & 0x80000000, ~u, u | 0x80000000)
    counts = np.bincount((key >> 24).astype(np.int64), minlength=256)
    return float(counts.max() / max(1, counts.sum()))


def leaves(obj) -> list:
    import mlx.core as mx

    if isinstance(obj, mx.array):
        return [obj]
    if isinstance(obj, dict):
        return [x for v in obj.values() for x in leaves(v)]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in leaves(v)]
    if getattr(type(obj), "__slots__", None) and not isinstance(obj, type):
        return [x for n in type(obj).__slots__ for x in leaves(getattr(obj, n, None))]
    if hasattr(obj, "__dict__") and not isinstance(obj, type):
        return [x for v in vars(obj).values() for x in leaves(v)]
    return []


async def main(
    model: str, out: str, ctxs: list[int], ablate: str = "", draft: str = "off"
) -> None:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4.family import qwen4_first_module
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver.driver import RoundDriver
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", draft)
    settings.set_override("YUNSHU_SPEC_CALIBRATE", False)
    settings.set_override("YUNSHU_APC_MEMORY_GB", 12.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    language = qwen4_first_module("language")
    from yunshu_engine.arch.qwen4 import flashnext as fn

    st = {"on": False, "sync": False}
    cats: dict[str, Cat] = {}

    def gate():
        return st["on"] and st["sync"]

    def ready(o):
        mx.eval(leaves(o))

    def prep(args):
        mx.eval(
            [
                x
                for a in args
                if isinstance(a, (mx.array, list, tuple))
                for x in leaves(a)
            ]
        )

    def wrap(owner, name, label, pre=False):
        cat = cats.setdefault(label, Cat())
        fn0 = getattr(owner, name)
        w = timed_sync(cat, fn0, gate, mx.synchronize, ready, prep if pre else None)
        setattr(owner, name, w)

    from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as fs

    if ablate == "select":
        # picks fixed to the last top_k complete blocks: no score gemm, no select kernel (output is wrong; timing only)
        def fixed(query, pooled, complete, top_k, divisor, keys_f32=None):
            picks = mx.maximum(
                complete[..., None] - top_k + mx.arange(top_k, dtype=mx.int32), -1
            )
            fs._SORTED[0] = picks
            return picks

        fs.select_tiled = fixed
    wrap(fs, "select_tiled", "select_tiled", pre=True)
    wrap(fs, "select_blocks", "select_kernel", pre=True)
    captured: list = []
    inner = fs.select_blocks

    def stash(*a, **k):
        if st["on"] and not st["sync"]:
            captured.append(a)
            del captured[:-40]
        return inner(*a, **k)

    fs.select_blocks = stash
    fwd = language._QWEN4_BATCH_INVARIANT_FORWARD
    wrap(fn, "qsa_rows", "qsa_total")
    wrap(language.QSAKVCache, "update_indexer", "index_update")
    wrap(language.QSAKVCache, "update_segments", "kv_update_segments")
    wrap(language.QSAKVCache, "update_and_fetch", "kv_update_and_fetch")
    wrap(language.Qwen4ExpQSAIndexer, "select_from_projected", "select")
    wrap(language, "dispatch_qsa_attention", "attend")
    wrap(language.Qwen4ExpAttention, "_prepare_projected_qkv", "prepare_qkv")
    for name, label in (
        ("_gated_delta", "gdn"),
        ("_gated_delta_rows", "gdn_rows"),
        ("_ple", "ple"),
    ):
        if hasattr(fwd, name):
            wrap(fwd, name, label)
    step0 = RoundDriver._decode_step
    steps: list = []

    def dec(driver):
        if not st["on"]:
            return step0(driver)
        mx.synchronize()
        for c in cats.values():
            c.s, c.n = 0.0, 0
        t = time.perf_counter()
        r = step0(driver)
        mx.synchronize()
        dt = time.perf_counter() - t
        steps.append(
            {"step": (dt, 1), **{k: (c.s, c.n) for k, c in cats.items() if c.n}}
        )
        return r

    RoundDriver._decode_step = dec
    res = {"draft": draft, "ablate": ablate}
    with open("/usr/share/dict/words") as handle:
        words = handle.read().split()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)
    for ctx in ctxs:
        random.seed(ctx)
        chosen = [random.choice(words) for _ in range(ctx)]
        tail = "\nWrite a long story about these words."
        # one encode gives the tokens-per-word rate; slice proportionally, then pop a few words to fit
        enc = tok.encode(" ".join(chosen) + tail)
        cut = max(1, int(len(chosen) * ctx / len(enc)))
        chosen = chosen[:cut]
        enc = tok.encode(" ".join(chosen) + tail)
        while len(enc) > ctx and chosen:
            chosen.pop()
            enc = tok.encode(" ".join(chosen) + tail)
        prompt = " ".join(chosen) + tail
        prompt_tokens = len(enc)
        print(
            f"ctx {ctx}: {len(chosen)} words, {prompt_tokens} prompt tokens", flush=True
        )
        for sync in (False, True):
            st["on"], st["sync"] = False, sync
            steps.clear()
            n = 0
            t_start = time.perf_counter()
            ttft = None
            stop = threading.Event()
            hb = heartbeat(stop, f"ctx {ctx} sync={sync}")
            async for _ in engine.generate_stream(
                messages=[{"role": "user", "content": prompt}],
                max_tokens=56,
                temperature=0,
                enable_thinking=False,
            ):
                if ttft is None:
                    ttft = time.perf_counter() - t_start
                n += 1
                if n == 8:
                    st["on"] = True
            stop.set()
            hb.join(timeout=1.0)
            st["on"] = False
            if not sync and len(captured) >= 10:
                import numpy as np

                real = list(captured)
                mx.eval([x for a in real for x in a if isinstance(x, mx.array)])
                ev = mx.eval
                shape = real[-1][0].shape
                synth = [
                    (mx.maximum(mx.random.normal(shape) * 0.3, 0), *a[1:])
                    for a in real[-10:]
                ]
                mx.eval([x[0] for x in synth])
                vals = np.asarray(mx.sum(mx.maximum(real[-1][0], 0), axis=1)).reshape(
                    -1
                )
                res[f"{ctx}-replay"] = {
                    "shape": list(shape),
                    "real_us_per_layer": replay_us(inner, real, 10, 15, ev),
                    "synthetic_us_per_layer": replay_us(inner, synth, 10, 15, ev),
                    "top_byte_share_real": round(top_byte_share(vals[vals > -1e30]), 4),
                    "top_byte_share_synth": round(
                        top_byte_share(
                            np.asarray(mx.sum(synth[0][0], axis=1)).reshape(-1)
                        ),
                        4,
                    ),
                }
                print(ctx, res[f"{ctx}-replay"], flush=True)
                if ablate == "dump":
                    np.savez(
                        f"{out}.{ctx}.npz",
                        raw=np.stack(
                            [
                                np.asarray(x[0]).reshape(x[0].shape[1], -1)
                                for x in real[-10:]
                            ]
                        ),
                        complete=np.array(
                            [int(np.asarray(x[1]).reshape(-1)[0]) for x in real[-10:]]
                        ),
                    )
            captured.clear()
            body = steps[WARM_STEPS:]
            if not body:
                raise SystemExit(f"no decode steps measured at ctx {ctx} sync={sync}")
            res[f"{ctx}-{'sync' if sync else 'pipe'}"] = {
                "n": len(body),
                "tokens": n,
                "prompt_tokens": prompt_tokens,
                "prompt_words": len(chosen),
                "ttft_s": round(ttft, 3) if ttft else None,
                "request_s": round(time.perf_counter() - t_start, 3),
                "cats": summarize(body),
            }
            print(ctx, sync, res[f"{ctx}-{'sync' if sync else 'pipe'}"], flush=True)
    res["complete"] = True
    tmp = out + ".tmp"
    with open(tmp, "w") as handle:
        json.dump(res, handle, ensure_ascii=False)
    import os

    os.replace(tmp, out)


if __name__ == "__main__":
    asyncio.run(
        main(
            sys.argv[1],
            sys.argv[2],
            [int(x) for x in sys.argv[3].split(",")],
            sys.argv[4] if len(sys.argv) > 4 else "",
            sys.argv[5] if len(sys.argv) > 5 else "off",
        )
    )
