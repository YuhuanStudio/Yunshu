"""Per-category decode-step timing of Qwen4 at N concurrent rows on the real engine (GPU; submit through gpuq).

    python scripts/research/concurrent_step_split.py --src <worktree> --model <dir> --rows 4 --mode sync|pipe --out <json>

sync: every category call (HC norm/project, PLE, QSA, GDN, MoE) is bracketed by evals, so each reports its own GPU+launch
      time; ``step`` is the whole synchronized _decode_step. Categories do not overlap, ``other`` is the remainder.
pipe: no extra syncs; ``step`` wall, host graph-build time of the forward, and wall ms per step with the real pipelining.
Fails closed (exit 1) when fewer than half the expected steps ran with all rows decoding."""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from pathlib import Path

CODE = (
    "Write a complete Python module that implements a thread-safe LRU cache with type hints, "
    "docstrings and unit tests. Do not stop early."
)


def require_rows_gdn(fwd, rows):
    """Fail instead of reporting zero GDN time for an uninstrumented multi-row path."""
    if rows > 1 and not hasattr(fwd, "_gated_delta_rows"):
        raise ValueError(
            "rows>1 capture needs _gated_delta_rows installed after engine start"
        )


def piece_text(piece):
    """Hash generated text, not per-request timing or identifiers."""
    return str(getattr(piece, "new_text", piece))


class Cats:
    """Per-step accumulation of seconds and call counts per category."""

    def __init__(self) -> None:
        self.cur: dict[str, float] = {}
        self.calls: dict[str, int] = {}
        self.steps: list[dict] = []

    def add(self, name: str, dt: float) -> None:
        self.cur[name] = self.cur.get(name, 0.0) + dt
        self.calls[name] = self.calls.get(name, 0) + 1

    def end_step(self, total: float, rows: int) -> None:
        self.steps.append(
            {"total": total, "rows": rows, "cats": self.cur, "calls": self.calls}
        )
        self.cur, self.calls = {}, {}


def summarize(steps: list[dict], rows: int) -> dict:
    good = [s for s in steps if s["rows"] == rows]
    names = sorted({k for s in good for k in s["cats"]})
    out = {
        "steps": len(good),
        "step_ms": round(statistics.median(s["total"] for s in good) * 1e3, 3)
        if good
        else None,
    }
    for n in names:
        out[n + "_ms"] = round(
            statistics.median(s["cats"].get(n, 0.0) for s in good) * 1e3, 3
        )
        out[n + "_calls"] = statistics.median(s["calls"].get(n, 0) for s in good)
    if good and out["step_ms"] is not None:
        out["other_ms"] = round(out["step_ms"] - sum(out[n + "_ms"] for n in names), 3)
    return out


async def main(args) -> int:
    sys.path.insert(0, str(Path(args.src) / "python"))
    import mlx.core as mx
    from mlx.utils import tree_flatten

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import hc as tf_hc
    from yunshu_engine.blocks.mlp import RoutedMoE
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver.driver import RoundDriver
    from yunshu_engine.types import EngineConfig

    settings.set_override("YUNSHU_DRAFT", "off")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(args.model, EngineConfig(prefill_step_size=2048))
    await engine.start()

    cats = Cats()
    import ctypes as _ct
    import os as _os

    cmetal = None
    if args.mode == "count":
        lib = _os.environ.get("DYLD_INSERT_LIBRARIES", "").split(":")[0]
        if "metalrt_trace" not in lib:
            print("FAIL: count mode needs the interposer", file=sys.stderr)
            return 2
        cmetal = _ct.CDLL(lib)
        cmetal.metalrt_end.argtypes = [_ct.c_char_p, _ct.c_int]
    state = {"on": False}
    sync = args.mode in ("sync", "count")
    count = args.mode == "count"

    def arrays(x):
        return [a for _, a in tree_flatten(x) if isinstance(a, mx.array)]

    def wrap(fun, name):
        def inner(*a, **k):
            if not state["on"]:
                return fun(*a, **k)
            if sync:
                mx.eval(arrays((a, k)))
                mx.synchronize()
            if count:
                cmetal.metalrt_begin()
            t = time.perf_counter()
            r = fun(*a, **k)
            if sync:
                mx.eval(arrays(r))
                mx.synchronize()
            if count:
                buf = _ct.create_string_buffer(1 << 16)
                n = cmetal.metalrt_end(buf, 1 << 16)
                cats.add(name, json.loads(buf.raw[:n].decode())["dispatches"] / 1e3)
                return r
            cats.add(name, time.perf_counter() - t)
            return r

        return inner

    # categories (module-global / class lookups at call time, so patching is seen)
    if args.ablate == "hc":
        # timing bound only: HC norm / project return the outputs of the first call of the same input shape
        def memo(fun):
            held: dict = {}

            def inner(h, *a, **k):
                key = (tuple(h.shape), str(k.get("write_back")), len(a))
                if key not in held:
                    held[key] = fun(h, *a, **k)
                    mx.eval(held[key])
                return held[key]

            return inner

        tf_hc.hc_norm = memo(tf_hc.hc_norm)
        orig_project = tf_hc.hc_project
        held_project: dict = {}

        def project_memo(hn, ssp, *a, **k):
            key = (tuple(hn.shape), id(a[0]) if a else 0)
            if key not in held_project:
                held_project[key] = orig_project(hn, ssp, *a, **k)
                mx.eval(held_project[key])
            return held_project[key]

        tf_hc.hc_project = project_memo
    if args.ablate == "moe":
        RoutedMoE.fused = lambda self, mixed: (
            "plain",
            (mixed.reshape(-1, mixed.shape[-1]),),
        )
    tf_hc.hc_norm = wrap(tf_hc.hc_norm, "hc_norm")
    tf_hc.hc_project = wrap(tf_hc.hc_project, "hc_project")
    if args.ablate == "qsa":
        # timing bound only: every full-attention layer's sequence mixer returns its input (cache not advanced)
        fn.qsa_rows = lambda fwd, attention, mixed, spans, *rest: [
            mixed[:, s:e] for s, e in spans
        ]
    fn.qsa_rows = wrap(fn.qsa_rows, "qsa")
    RoutedMoE.fused = wrap(RoutedMoE.fused, "moe")
    RoutedMoE.verified = wrap(RoutedMoE.verified, "moe_verified")
    fn._prepare = wrap(fn._prepare, "prepare")
    from yunshu_engine.arch.qwen4.kernels import qwen4_gdn  # noqa: F401

    ql = fn.qwen4_first_module("language")
    fwd = ql._QWEN4_BATCH_INVARIANT_FORWARD
    fwd._ple = wrap(fwd._ple, "ple")
    for name in ("_gated_delta_rows", "_gated_delta"):
        if hasattr(fwd, name):
            setattr(fwd, name, wrap(getattr(fwd, name), "gdn"))
    try:
        require_rows_gdn(fwd, args.rows)
    except ValueError as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        return 2
    if args.ablate == "gdn":
        fwd._gated_delta_rows = lambda layer, mixed, *rest: mixed
        fwd._gated_delta = lambda layer, mixed, *rest: mixed
    host = {"fwd": 0.0}
    orig_forward = fn.FlashNextBatch.forward

    def forward(self, *a, **k):
        t = time.perf_counter()
        try:
            return orig_forward(self, *a, **k)
        finally:
            if state["on"]:
                host["fwd"] += time.perf_counter() - t

    fn.FlashNextBatch.forward = forward

    import cProfile
    import os
    import pstats

    prof = cProfile.Profile()
    import ctypes

    metal = None
    busy: dict = {}
    if args.busy:
        import os as _os

        lib = _os.environ.get("DYLD_INSERT_LIBRARIES", "").split(":")[0]
        if "metalrt_trace" not in lib:
            print(
                "FAIL: --busy needs DYLD_INSERT_LIBRARIES=libmetalrt_trace*.dylib",
                file=sys.stderr,
            )
            sys.exit(2)
        metal = ctypes.CDLL(lib)
        metal.metalrt_end.argtypes = [ctypes.c_char_p, ctypes.c_int]
    step = RoundDriver._decode_step
    seen = {"n": 0}

    def dec(driver):
        if not state["on"]:
            return step(driver)
        rows = len(getattr(driver, "rows", []) or [])
        seen["n"] += 1
        if sync:
            mx.synchronize()
        host["fwd"] = 0.0
        if metal is not None:
            if seen["n"] == 40:
                mx.synchronize()
                busy["_t0"] = time.perf_counter()
                metal.metalrt_begin()
            elif seen["n"] == 40 + args.busy:
                mx.synchronize()
                buf = ctypes.create_string_buffer(1 << 16)
                n = metal.metalrt_end(buf, 1 << 16)
                m = json.loads(buf.raw[:n].decode())
                busy["window_wall_ms_per_step"] = (
                    (time.perf_counter() - busy.pop("_t0")) * 1e3 / args.busy
                )
                busy["raw"] = m
                busy.update(
                    busy_ms_per_step=m["busy_union_ms"] / args.busy,
                    dispatches_per_step=m["dispatches"] / args.busy,
                    cbs_per_step=m["cbs"] / args.busy,
                    span_ms_per_step=m["first_to_last_ms"] / args.busy,
                )
        t = time.perf_counter()
        prof_on = args.profile_steps and 60 <= seen["n"] < 60 + args.profile_steps
        if prof_on:
            prof.enable()
        try:
            r = step(driver)
        finally:
            if prof_on:
                prof.disable()
        if sync:
            mx.synchronize()
        cats.end_step(time.perf_counter() - t, rows)
        cats.steps[-1]["host_fwd"] = host["fwd"]
        return r

    RoundDriver._decode_step = dec

    texts: dict[int, list] = {}

    async def one(i: int, max_tokens: int) -> int:
        n = 0
        async for piece in engine.generate_stream(
            messages=[{"role": "user", "content": CODE}],
            max_tokens=max_tokens,
            temperature=0,
            enable_thinking=False,
        ):
            n += 1
            if max_tokens > 24:
                # RequestOutput is a dataclass — str() would hash request_id/ttft metadata,
                # not the text. Hash the delta text so identical prompts give identical shas.
                texts.setdefault(i, []).append(piece_text(piece))
        return n

    await asyncio.gather(*(one(i, 24) for i in range(args.rows)))
    state["on"] = True
    t0 = time.perf_counter()
    got = await asyncio.gather(*(one(i, args.tokens) for i in range(args.rows)))
    wall = time.perf_counter() - t0
    state["on"] = False
    res = summarize(cats.steps[3:], args.rows)
    full = [s for s in cats.steps[3:] if s["rows"] == args.rows]
    res["host_fwd_ms"] = (
        round(statistics.median(s["host_fwd"] for s in full) * 1e3, 3) if full else None
    )
    res.update(
        mode=args.mode,
        rows=args.rows,
        tokens=sum(got),
        agg_tok_s=round(sum(got) / wall, 1),
        wall_s=round(wall, 2),
    )
    import hashlib

    res["text_sha"] = [
        hashlib.sha1("".join(texts.get(i, [])).encode()).hexdigest()[:12]
        for i in range(args.rows)
    ]
    res.update(busy)
    if args.busy and not busy:
        print("FAIL: busy window never closed", file=sys.stderr)
        return 1
    if args.profile_steps:
        n = args.profile_steps
        rows = [
            {
                "fn": f"{os.path.basename(f)}:{ln}:{nm}",
                "calls": nc / n,
                "own_us": tt / n * 1e6,
                "cum_us": ct / n * 1e6,
            }
            for (f, ln, nm), (_c, nc, tt, ct, _x) in pstats.Stats(prof).stats.items()
        ]
        res["top_own"] = sorted(rows, key=lambda r: -r["own_us"])[:50]
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))
    if res["steps"] < args.tokens // 2:
        print("FAIL: too few full-width steps", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--mode", choices=["sync", "pipe", "count"], default="sync")
    ap.add_argument("--busy", type=int, default=0, help="steps in the GPU busy window")
    ap.add_argument(
        "--ablate", choices=["none", "qsa", "gdn", "hc", "moe"], default="none"
    )
    ap.add_argument("--profile-steps", type=int, default=0)
    ap.add_argument("--out", required=True)
    sys.exit(asyncio.run(main(ap.parse_args())))
