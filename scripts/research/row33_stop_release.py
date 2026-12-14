"""SPEC-33: what keeps a stopped engine's weights alive — the probe.

One gpuq job: load Qwen4, run one short request and one APC-hit repeat, ``stop()``, and record
mx.get_active_memory() / mx.get_cache_memory() / the process RSS after stop, against the baseline
before load. A weakref to one weight array (taken before stop; the strong local is dropped before
the check, so only a real holder keeps it alive) says whether the model died; if it is still alive,
the gc.get_referrers chain (3 levels, type + dict keys + module) is printed — that chain names the
holder, with file:line from the report. The whole cycle runs TWICE in one process: the second
stop's after-memory minus the first's is the per-engine accumulation (the S29 probe saw ~17 GB per
engine across stop()+clear_cache on the pre-SPEC-30 base).

    python scripts/research/row33_stop_release.py --model DIR --out results/row33-stop-release.json

GPU only through gpuq (--quiet, honest --mem-gb). Exits non-zero on a crash; a detected leak is a
RESULT (leak_detected in the JSON, rc=0) — the fix follows the chain.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import os
import subprocess
import sys
import time
import weakref
from pathlib import Path

GIB = 2**30


def log(msg: str) -> None:
    print(f"[s33 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def rss_gib() -> float:
    out = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return int(out.stdout.strip()) * 1024 / GIB
    except ValueError:
        return -1.0


def mx_metrics() -> tuple[float, float]:
    import mlx.core as mx

    gc.collect()
    mx.clear_cache()
    return float(mx.get_active_memory()) / GIB, float(mx.get_cache_memory()) / GIB


def _language_model(model):
    """The language model behind the engine's model object (the wrapper's .model when present)."""
    lm = getattr(model, "language_model", None) or model
    return getattr(lm, "model", lm)


def _one_weight(model):
    """One weight array of the first layer, for the weakref (defensive getattr chain)."""
    layer = _language_model(model).layers[0]
    for path in (
        ("self_attn", "q_proj", "weight"),
        ("linear_attn", "out_proj", "weight"),
        ("mlp", "experts", "0", "gate_proj", "weight"),
    ):
        obj = layer
        for part in path:
            obj = getattr(obj, part, None) if obj is not None else None
        if obj is not None:
            return obj
    raise RuntimeError("no weight array found on layer 0")


PROBE_FILE = __file__


def _probe_owned(r) -> bool:
    """True for the probe's OWN frames/coroutines/tasks: v2's scan was contaminated by the
    `leaked = wref()` strong ref in cycle()'s frame (a `coroutine` referrer of the weight and the
    asyncio `Task` running it — both the probe's own). A referrer owned by this script's code (or
    an asyncio Task whose coroutine is) is the scanner looking at itself, not a holder."""
    tn = type(r).__name__
    if tn == "frame":
        code = getattr(r, "f_code", None)
        return code is not None and code.co_filename == PROBE_FILE
    code = getattr(r, "cr_code", None)  # coroutine
    if code is None and tn == "Task":
        coro = r.get_coro() if hasattr(r, "get_coro") else None
        code = getattr(coro, "cr_code", None)
    return code is not None and getattr(code, "co_filename", None) == PROBE_FILE


def referrer_chain(obj, wref, depth: int = 3) -> list:
    """gc.get_referrers walked `depth` levels, probe-owned frames filtered: each referrer's type,
    module, dict keys (when a dict) or length (when a sequence) — the chain that names the holder.
    The weight is already known alive (the leak), so the walk may hold temporary strong refs to the
    referrers; they are released when this function returns and mask nothing."""
    levels: list = []
    current: list = [obj]
    for _ in range(depth):
        entries: list = []
        following: list = []
        for o in current:
            for r in gc.get_referrers(o):
                if r is wref or r is current or r is levels or _probe_owned(r):
                    continue
                entry = {"type": type(r).__name__}
                entry["module"] = getattr(type(r), "__module__", "")
                if isinstance(r, dict):
                    entry["keys"] = [str(k)[:48] for k in list(r)[:6]]
                    entry["len"] = len(r)
                elif isinstance(r, (list, tuple)):
                    entry["len"] = len(r)
                qn = getattr(r, "__qualname__", None)
                if qn:
                    entry["qualname"] = qn
                entries.append(entry)
                following.append(r)
        levels.append(entries)
        current = following
    return levels


def holder_paths(
    weight, wref, max_depth: int = 26, max_branch: int = 20, max_paths: int = 12
) -> dict:
    """BFS the referrer graph from the leaked weight, recording PATHS (the coarse level walk
    flattens referrers across objects and cannot name the top holder). A path ends when a referrer
    is a module's __dict__ (the global holder) or is held directly by one. Probe-owned frames are
    filtered (v2's contamination); depth 10 because weight -> QuantizedLinear -> GDN -> layer ->
    layers list -> model is already ~6 levels and the holder sits above it."""
    import sys
    from collections import deque

    def desc(r):
        e = {"type": type(r).__name__, "module": getattr(type(r), "__module__", "")}
        if isinstance(r, dict):
            e["keys"] = [str(k)[:40] for k in list(r)[:6]]
            e["len"] = len(r)
        elif isinstance(r, (list, tuple)):
            e["len"] = len(r)
        qn = getattr(r, "__qualname__", None) or getattr(r, "__name__", None)
        if qn:
            e["name"] = str(qn)[:60]
        # a suspended generator/coroutine/frame IS a holder the module-global test cannot see:
        # name the code that owns it (file, qualname, line)
        code = getattr(r, "cr_code", None) or getattr(r, "f_code", None)
        if code is None and type(r).__name__ == "Task":
            coro = r.get_coro() if hasattr(r, "get_coro") else None
            code = getattr(coro, "cr_code", None)
        if code is not None:
            e["code"] = f"{getattr(code, 'co_filename', '?').split('/')[-1]}:"
            e["code"] += (
                f"{getattr(code, 'co_name', '?')}@{getattr(code, 'co_firstlineno', '?')}"
            )
        if type(r).__name__ in ("generator", "async_generator"):
            try:
                gi = r.gi_frame
                e["gen_state"] = (
                    "suspended" if gi is not None and gi.f_lasti >= 0 else "done"
                )
                if gi is not None:
                    e["gen_line"] = gi.f_lineno
            except Exception:
                pass
        return e

    mod_dicts = {}
    for name, mod in list(sys.modules.items()):
        d = getattr(mod, "__dict__", None)
        if isinstance(d, dict):
            mod_dicts[id(d)] = name
    seen = {id(weight), id(wref)}
    paths: list = []
    frontier: list = []
    q = deque([(weight, [])])
    while q and len(paths) + len(frontier) < max_paths * 2:
        obj, path = q.popleft()
        if len(path) >= max_depth:
            if len(frontier) < max_paths:
                frontier.append(path + ["<depth frontier>"])
            continue
        refs = []
        for r in gc.get_referrers(obj):
            if id(r) in seen or _probe_owned(r):
                continue
            seen.add(id(r))
            refs.append(r)
        for r in refs[:max_branch]:
            np = path + [desc(r)]
            if id(r) in mod_dicts:
                paths.append(np + [f"GLOBAL: module {mod_dicts[id(r)]}.__dict__"])
                continue
            held = None
            for r2 in gc.get_referrers(r):
                if id(r2) in mod_dicts:
                    held = f"GLOBAL: {mod_dicts[id(r2)]}.__dict__"
                    break
            if held:
                paths.append(np + [held])
                continue
            q.append((r, np))
    return {"global_paths": paths, "frontier_paths": frontier}


async def cycle(model_path: str, apc_warm: bool) -> dict:
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    base_active, base_cache = mx_metrics()
    eng = Engine(model_path, EngineConfig())
    await eng.start()
    loaded_active, loaded_cache = mx_metrics()
    weight = _one_weight(eng._model)
    wref = weakref.ref(weight)
    prompt = [{"role": "user", "content": "Name one function in one sentence."}]
    out1 = await eng.generate(messages=prompt, max_tokens=24, temperature=0.0)
    assert out1, "first request produced nothing"
    out2 = None
    if apc_warm:
        out2 = await eng.generate(messages=prompt, max_tokens=24, temperature=0.0)
        assert out2, "APC-hit repeat produced nothing"
    await eng.stop()
    del eng, out1, out2, weight  # the strong local must not be the only holder
    after_active, after_cache = mx_metrics()
    alive = wref() is not None
    res = {
        "before_load": {
            "active_gib": round(base_active, 3),
            "cache_gib": round(base_cache, 3),
        },
        "loaded": {
            "active_gib": round(loaded_active, 3),
            "rss_gib": round(rss_gib(), 2),
        },
        "after_stop": {
            "active_gib": round(after_active, 3),
            "cache_gib": round(after_cache, 3),
            "rss_gib": round(rss_gib(), 2),
        },
        "weight_weakref_alive_after_stop": alive,
    }
    # what is still scheduled after stop: a pending task's frame can hold the runner (a task ->
    # coroutine -> frame -> locals -> runner -> model -> weights is the holder path a module-global
    # BFS never terminates on), and gc.garbage names uncollectable __del__ cycles
    import asyncio as _asyncio
    import threading as _threading

    tasks = []
    for t in _asyncio.all_tasks():
        coro = t.get_coro()
        code = getattr(coro, "cr_code", None)
        tasks.append(
            {
                "name": t.get_name(),
                "done": t.done(),
                "coro": getattr(code, "co_name", "?"),
                "file": str(getattr(code, "co_filename", "?")).split("/")[-1],
                "line": getattr(code, "co_firstlineno", "?"),
            }
        )
    res["pending_tasks_after_stop"] = tasks
    res["threads_after_stop"] = [t.name for t in _threading.enumerate()]
    res["gc_garbage_len"] = len(gc.garbage)
    # a blocked thread's frame chain is a GC root a module-global BFS never sees: dump each live
    # thread's frames (code + the engine-side locals they hold)
    import sys as _sys

    thread_frames = []
    for t in _threading.enumerate():
        frame = _sys._current_frames().get(t.ident)
        chain = []
        depth = 0
        while frame is not None and depth < 8:
            code = frame.f_code
            engine_locals = {
                k: type(v).__name__
                for k, v in frame.f_locals.items()
                if getattr(type(v), "__module__", "").split(".")[0]
                in ("yunshu_engine", "mlx_vlm", "mlx")
                and not isinstance(v, (int, float, str, bytes, bool))
            }
            chain.append(
                {
                    "code": f"{code.co_filename.split('/')[-1]}:{code.co_name}@{code.co_firstlineno}",
                    "engine_locals": engine_locals,
                }
            )
            frame = frame.f_back
            depth += 1
        thread_frames.append({"thread": t.name, "daemon": t.daemon, "frames": chain})
    res["thread_frames_after_stop"] = thread_frames
    if alive:
        log("weight still alive after stop — referrer chain + holder paths:")
        leaked = wref()
        res["referrer_chain"] = referrer_chain(leaked, wref)
        res["holder_paths"] = holder_paths(leaked, wref)
        log(json.dumps(res["referrer_chain"])[:1500])
        log(json.dumps(res["holder_paths"])[:6000])
    return res


async def main(args) -> int:
    if args.dry_run:
        print("dry-run OK: SPEC-33 stop-release probe")
        return 0

    results: dict = {"model": args.model, "cycles": []}
    for i in (1, 2):
        log(f"cycle {i}: load -> request -> stop")
        res = await cycle(args.model, apc_warm=(i == 1))
        results["cycles"].append(res)
        after = res["after_stop"]
        log(
            f"cycle {i} after stop: active {after['active_gib']:.2f} GiB, cache "
            f"{after['cache_gib']:.2f} GiB, rss {after['rss_gib']:.2f} GiB, weight alive: "
            f"{res['weight_weakref_alive_after_stop']}"
        )
    c1, c2 = results["cycles"]
    results["leak_detected"] = any(
        c["weight_weakref_alive_after_stop"] for c in results["cycles"]
    )
    results["second_stop_minus_first_active_gib"] = round(
        c2["after_stop"]["active_gib"] - c1["after_stop"]["active_gib"], 3
    )
    results["after_stop_minus_before_load_gib"] = round(
        c1["after_stop"]["active_gib"] - c1["before_load"]["active_gib"], 3
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))
    print(json.dumps(results, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.exit(asyncio.run(main(a)))
