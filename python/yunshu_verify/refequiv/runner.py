"""Refactor equivalence of two trees: dispatch-trace equality and host overhead per round, then the speed-pair decision.

``measure`` runs inside one gpuq job: it starts a worker per tree (worker.py, the real engine on the real checkpoint under the
Metal interposer), diffs the captured decode round and prefill span, compares the exact Python call counts, and times host
steps with the two workers alternating (ABAB, per-rep medians paired). The base-vs-base noise of the same timing run sets the
threshold below which a host-time difference is not reported. ``main`` is the command line (``yunshu-verify refequiv``).

Verdict: PASS = dispatch traces identical and host time within noise (no speed pair needed); FAIL = a trace differs or the host
time is clearly slower; INCONCLUSIVE = the host time CI crosses the threshold. ``speed_pairs`` says whether the speed stage is
worth its GPU minutes.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

from .. import hermetic, paths
from . import accepted, basecache, cost
from . import trace_diff as td
from .basecache import BaseCache

DYLIB = str(paths.METALRT / "libmetalrt_trace6.dylib")
WORKER = Path(__file__).with_name("worker.py")
# the host-overhead decision floor (compare); cmd_refequiv refuses fewer at submit
MIN_REPS = 8
# measured: a tree against itself, cand-base median -2.0 ms of 19 ms (slice2 dflash, 11-20)
PROCESS_SPREAD = 0.10


def _library_root(model: str) -> Path:
    from ..target import library_root

    return library_root(Path(model))


class Worker:
    """One worker process; ``ready`` is its first JSON line. Tests replace this with an in-memory fake."""

    def __init__(
        self,
        tree: str,
        model: str,
        mode: str,
        ctx: int,
        log: Path,
        python: str = sys.executable,
        extra_env: dict[str, str] | None = None,
        prefill_nth: int = 1,
    ):
        env, self.home = (
            # never the caller's HOME / YUNSHU_* (a stale APC disk key made workers hit each other's checkpoints)
            hermetic.scrub(
                {
                    "PYTHONPATH": f"{tree}/python",
                    "DYLD_INSERT_LIBRARIES": DYLIB,
                    # the measurement is about the engine, not the disk tier (both spellings: the setting is being renamed)
                    **hermetic.APC_DISK_OFF,
                    "YUNSHU_MODELS_DIR": str(
                        _library_root(model)
                    ),  # the drafter auto-detect searches it; the empty HOME has none
                    **(extra_env or {}),
                }
            )
        )
        self.declared = {k for k in env if k.startswith("YUNSHU_")}
        self.log = open(log, "wb")  # noqa: SIM115 - closed in quit()
        self.p = subprocess.Popen(
            [
                python,
                str(WORKER),
                "--model",
                model,
                "--mode",
                mode,
                "--ctx",
                str(ctx),
                "--prefill-nth",
                str(prefill_nth),
            ],
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
        )
        self.ready = self._read()["ready"]
        bad = hermetic.undeclared(self.ready.get("settings_rows", []), self.declared)
        # fail closed: a setting the user's file or environment brought in would be measured as if it were the engine
        if bad:
            self.quit()
            raise RuntimeError(
                f"worker has undeclared settings from the user file or environment: {bad}"
            )
        self.ready["settings"] = hermetic.non_default(
            self.ready.pop("settings_rows", [])
        )

    def _read(self) -> dict:
        line = cast("Any", self.p.stdout).readline()
        if not line:
            rc = self.p.wait()
            raise RuntimeError(
                f"worker exited rc={rc} before answering (see {self.log.name})"
            )
        return cast("dict[str, Any]", json.loads(line))

    def timing(self, steps: int) -> dict:
        cast("Any", self.p.stdin).write(f"timing {steps}\n")
        cast("Any", self.p.stdin).flush()
        return self._read()

    def quit(self) -> None:
        if getattr(
            self, "_quit", False
        ):  # measure() quits the candidate early and again in its finally
            return
        self._quit = True
        try:
            cast("Any", self.p.stdin).write("quit\n")
            cast("Any", self.p.stdin).flush()
            self.p.wait(timeout=60)
        except Exception:  # noqa: BLE001
            self.p.kill()
        self.log.close()
        shutil.rmtree(self.home, ignore_errors=True)


def rep_medians(runs: list[dict], key: str = "host_us") -> list[float]:
    return [statistics.median(r[key]) for r in runs if r[key]]


def cost_of(traces: dict, base_ready: dict, cand_ready: dict) -> dict | None:
    """The M25 prediction of the decode round for each tree (None when the interposer build has no bytes dump)."""
    if not base_ready.get("decode_bytes") or not cand_ready.get("decode_bytes"):
        return None
    side = {}
    for who, ready in (("base", base_ready), ("cand", cand_ready)):
        names = [d.name for d in td.parse_dump(ready["decode_trace"])]
        side[who] = cost.round_cost(names, cost.parse_bytes(ready["decode_bytes"]))
    d = traces["decode"]
    out = cost.compare_costs(
        side["base"], side["cand"], bool(d["only_base"] or d["only_cand"])
    )
    return {**out, "base": side["base"], "cand": side["cand"]}


def compare(
    base_ready: dict,
    cand_ready: dict,
    base_runs: list[dict],
    cand_runs: list[dict],
    floor_us: float = 20.0,
    proc_runs: tuple[list[dict], list[dict]] | None = None,
    streamed: bool = False,
    control_ready: dict | None = None,
) -> dict:
    """The whole judgment from the two workers' ready records and their alternating timing runs (pure, unit-tested). ``streamed``: the
    model's experts stream from the SSD, so its prefill trace is compared without the slot-fill copies (``td.diff_streamed``)."""
    traces = {}
    for what in ("decode", "prefill"):
        diff = td.diff_streamed if (streamed and what == "prefill") else td.diff_traces
        args = (
            td.parse_dump(base_ready[f"{what}_trace"]),
            td.parse_dump(cand_ready[f"{what}_trace"]),
        )
        if streamed and what == "prefill":
            keys = ("prefill_misses",)
            m = tuple(r.get(keys[0]) for r in (base_ready, cand_ready))
            ctl = (
                td.parse_dump(control_ready["prefill_trace"]) if control_ready else None
            )
            traces[what] = td.diff_streamed(
                *args,
                misses=None if None in m else cast(tuple[int, int], m),
                control=ctl,
            )  # type: ignore[arg-type]
        else:
            traces[what] = diff(*args)
    counts = td.count_diff(base_ready["decode_counts"], cand_ready["decode_counts"])
    b, c = rep_medians(base_runs), rep_medians(cand_runs)
    n = min(len(b), len(c))
    if n < MIN_REPS:
        raise ValueError(
            f"only {n} paired reps: host overhead needs at least {MIN_REPS}"
        )
    ci = td.median_diff_ci(b[:n], c[:n])
    # noise of the same measurement: consecutive base reps are a base-vs-base pair (no real difference between them)
    be, bo = b[0::2], b[1::2]
    aa = td.median_diff_ci(be[: len(bo)], bo[: len(be)])
    # two engine processes of the SAME tree differ in host time by a few percent (memory layout, allocator state); the in-process
    # base-vs-base noise cannot see that, so the threshold never goes below PROCESS_SPREAD of the host time (call counts stay exact)
    thr = td.threshold_from_noise(
        aa, floor_us=max(floor_us, PROCESS_SPREAD * statistics.median(b))
    )
    spread = None
    if (
        proc_runs is not None
        # a second process of the BASE tree timed against the first: what two processes of one tree differ by
    ):
        pa, pb = rep_medians(proc_runs[0]), rep_medians(proc_runs[1])
        k = min(len(pa), len(pb))
        if k >= MIN_REPS:
            spread = td.median_diff_ci(pa[:k], pb[:k])
            thr = max(
                thr,
                abs(spread["lo"]),
                abs(spread["hi"]),
                # two engine processes of one tree differed by 30 % (11-20, 27B), far over PROCESS_SPREAD
            )
    # a CI beyond the floor is a host change; with no second process of the base to tell a per-process offset from a change, the floor is
    # the measured process spread of one tree (PROCESS_SPREAD) instead
    host_floor = (
        floor_us
        if spread is not None
        else max(floor_us, PROCESS_SPREAD * statistics.median(b))
    )
    verdict_host = td.host_verdict(ci, thr, host_floor, spread)
    costs = cost_of(traces, base_ready, cand_ready)
    equal = all(t["equal"] for t in traces.values())
    run_pairs, why = td.needs_speed_pairs(equal, counts["equal"], verdict_host)
    if (
        not equal
        and costs is not None
        and not costs["wall_pairs"]
        and verdict_host == "same"
    ):
        # M25: the launch shapes changed but no kernel was added, removed or replaced, the modeled round time does not move and the host
        # time is the same: wall-clock pairs would measure noise
        run_pairs, why = (
            False,
            f"dispatch trace differs; cost model: {costs['why']}; host time within noise",
        )
    status = (
        "PASS"
        if equal and verdict_host == "same"
        else (
            "INCONCLUSIVE"
            if equal and verdict_host in ("unclear", "faster")
            else "FAIL"
        )
    )
    return {
        "status": status,
        "dispatch_trace": traces,
        "call_counts": counts,
        "host_us_per_round": {
            "base_median": statistics.median(b),
            "cand_median": statistics.median(c),
            "diff": ci,
            "aa_noise": aa,
            "process_spread": spread,
            "threshold_us": thr,
            "verdict": verdict_host,
            "reps": n,
        },
        "cost": costs,
        "speed_pairs": run_pairs,
        "speed_pairs_reason": why,
    }


# two resident workers must fit the M5's gpuq budget (about 101 GiB); a model above half of it runs serially
RESIDENT_PAIR_MAX_GB = 96.0


def control_check(
    res: dict,
    base_ready: dict,
    base2_ready: dict,
    cand_ready: dict,
    outdir: Path,
    mode: str,
    streamed: bool = False,
) -> dict:
    """The control process of the BASE tree must dispatch what the base process did. When it does not, the trace of ONE tree differs between two
    processes (a nondeterministic dispatch: 11-24 the 27B dflash decode gave 1520 dispatches once and 1519 on the same commit later): a candidate
    difference cannot then be told from that noise, so a trace FAIL becomes INCONCLUSIVE and the raw traces of all three workers are kept next to
    the logs for the root cause."""
    out: dict[str, Any] = {}
    for what in ("decode", "prefill"):
        a, b = (
            td.parse_dump(base_ready[f"{what}_trace"]),
            td.parse_dump(base2_ready[f"{what}_trace"]),
        )
        if (
            streamed and what == "prefill"
            # the same judgment the candidate gets (slot-fill copies explained by arena loads)
        ):
            m = tuple(r.get("prefill_misses") for r in (base_ready, base2_ready))
            d = td.diff_streamed(a, b, misses=None if None in m else m)  # type: ignore[arg-type]
        else:
            d = td.diff_traces(a, b)
        if not d["equal"]:
            out[what] = {
                k: d[k]
                for k in (
                    "count_base",
                    "count_cand",
                    "first_index",
                    "first_base",
                    "first_cand",
                    "context",
                    "why",
                )
                if k in d
            }
    res["control_trace"] = {"equal": not out, **out}
    outdir.mkdir(parents=True, exist_ok=True)
    for who, ready in (
        ("base", base_ready),
        ("base2", base2_ready),
        ("cand", cand_ready),
    ):
        for what in ("decode", "prefill"):
            (outdir / f"{mode}-{who}-{what}.trace").write_text(ready[f"{what}_trace"])
    if out and res["status"] == "FAIL":
        res["status"] = "INCONCLUSIVE"
        res["inconclusive_reason"] = (
            "the dispatch trace of the base tree differs between two of its own processes (nondeterministic): the candidate difference is not attributable"
        )
    return res


def streamed_footprint(entry: dict) -> tuple[float, dict]:
    """(gpuq reservation in GB, env both trees get) of a refequiv session. A model whose checkpoint does not fit the machine
    serves with streamed experts, and the engine's automatic plan then takes the whole memory budget (GLM-5.3: planned 107 GiB,
    the interposer once retained every expert read buffer of the captured prefill: job peak 224 GB, 97 GB of swap, fixed by metalrt_cap_retain(0); the pin keeps the run's footprint modest anyway): the catalog pins a modest resident
    share (``refequiv_estream``) and a reservation sized to that plan (``mem_gb_refequiv``), the same on both trees. Other models:
    the catalog's ``mem_gb`` and no env."""
    mem = float(entry.get("mem_gb_refequiv") or entry.get("mem_gb", 60))
    share = entry.get("refequiv_estream")
    return mem, ({"YUNSHU_ESTREAM_RESIDENT": str(share)} if share else {})


def _streams(*envs: dict | None) -> bool:
    """True when either arm pins a resident expert share (the model streams its experts: its prefill trace has residency-dependent copies)."""
    return any(
        float((e or {}).get("YUNSHU_ESTREAM_RESIDENT", 0) or 0) > 0 for e in envs
    )


def serial_needed(mem_gb: float) -> bool:
    return 2 * mem_gb > RESIDENT_PAIR_MAX_GB


def measure(
    base_tree: str,
    cand_tree: str,
    model: str,
    mode: str,
    *,
    ctx: int = 1024,
    reps: int = 12,
    steps: int = 24,
    outdir: Path,
    spawn: Callable[..., Worker] = Worker,
    base_env: dict[str, str] | None = None,
    cand_env: dict[str, str] | None = None,
    prefill_nth: int = 1,
    serial: bool = False,
    base_cache: BaseCache | None = None,
) -> dict:
    """``base_cache``: a stored base arm of the same tree / model / settings stands for the base and control workers (only the candidate
    loads); it can only confirm: a verdict other than PASS against it re-runs the live measurement. ``serial``: one worker resident at a time (base, then candidate, then the control copy of base), for a model whose footprint twice does
    not fit the job's memory (Flash-Next: 11-23 the two resident workers swapped 190 GB and the job was stopped)."""
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def kw(
        env: dict[str, str] | None,
    ) -> (
        dict
    ):  # only what was asked for: a test's fake spawn keeps the five-argument form
        return {
            **({"extra_env": env} if env else {}),
            **({"prefill_nth": prefill_nth} if prefill_nth != 1 else {}),
        }

    ckey = (
        basecache.key(
            base_tree,
            model,
            mode,
            ctx,
            reps,
            steps,
            prefill_nth,
            base_env,
            DYLIB,
            serial,
        )
        if base_cache is not None
        else None
    )
    hit = base_cache.load(ckey) if base_cache is not None else None
    if hit is not None:
        cres = _measure_against_cached(
            spawn,
            kw,
            hit,
            cand_tree,
            model,
            mode,
            ctx,
            reps,
            steps,
            outdir,
            cand_env,
            base_tree,
            base_env,
            prefill_nth,
            t0,
        )
        if cres["status"] == "PASS":
            return cres
        print(
            f"refequiv {mode}: cached base gave {cres['status']}; re-running the base live",
            flush=True,
        )
    res = _measure_live(
        spawn,
        kw,
        serial,
        base_tree,
        cand_tree,
        model,
        mode,
        ctx,
        reps,
        steps,
        outdir,
        t0,
        base_env,
        cand_env,
        prefill_nth,
        base_cache,
        ckey,
    )
    if hit is not None:
        res["base_cache"] = "fallback: cached base was not a PASS"
    return res


def _measure_against_cached(
    spawn,
    kw,
    hit,
    cand_tree,
    model,
    mode,
    ctx,
    reps,
    steps,
    outdir,
    cand_env,
    base_tree,
    base_env,
    prefill_nth,
    t0,
) -> dict:
    cand = spawn(
        cand_tree, model, mode, ctx, outdir / f"{mode}-cand.log", **kw(cand_env)
    )
    try:
        cand_runs = []
        for i in range(reps):
            cand_runs.append(cand.timing(steps))
            print(
                f"refequiv {mode} cand rep {i + 1}/{reps} (base from cache)", flush=True
            )
        res = compare(
            hit["ready"], cand.ready, hit["runs"], cand_runs,
            proc_runs=(hit["proc_runs"][0], hit["proc_runs"][1]), streamed=_streams(base_env, cand_env),
        )  # fmt: skip
    finally:
        cand.quit()
    res.update(
        mode=mode, model=model, ctx=ctx, prefill_nth=prefill_nth, base_cache="hit",
        base_env=base_env or {}, cand_env=cand_env or {}, base_tree=base_tree, cand_tree=cand_tree,
        wall_s=round(time.time() - t0, 1),
        settings={"base": hit["ready"].get("settings", {}), "cand": cand.ready.get("settings", {})},
    )  # fmt: skip
    return res


def _measure_live(spawn, kw, serial, base_tree, cand_tree, model, mode, ctx, reps, steps, outdir, t0, base_env, cand_env, prefill_nth, base_cache, ckey) -> dict:  # fmt: skip
    if serial:
        return _measure_serial(
            spawn, kw, base_tree, cand_tree, model, mode, ctx, reps, steps, outdir, t0,
            base_env, cand_env, prefill_nth, base_cache, ckey,
        )  # fmt: skip
    base = spawn(
        base_tree, model, mode, ctx, outdir / f"{mode}-base.log", **kw(base_env)
    )
    try:
        cand = spawn(
            cand_tree, model, mode, ctx, outdir / f"{mode}-cand.log", **kw(cand_env)
        )
    except Exception:
        base.quit()
        raise
    try:
        base_runs, cand_runs = [], []
        for _ in range(
            reps
            # ABAB: one rep each, alternating, so a drifting machine hits both arms alike
        ):
            base_runs.append(base.timing(steps))
            cand_runs.append(cand.timing(steps))
            print(f"refequiv {mode} rep {len(base_runs)}/{reps}", flush=True)
        # the control process takes its memory: two resident workers at a time, as before
        cand.quit()
        base2 = spawn(
            base_tree, model, mode, ctx, outdir / f"{mode}-base2.log", **kw(base_env)
        )
        try:
            pa, pb = [], []
            for _ in range(reps):
                pa.append(base.timing(steps))
                pb.append(base2.timing(steps))
        finally:
            base2.quit()
        res = compare(
            base.ready,
            cand.ready,
            base_runs,
            cand_runs,
            proc_runs=(pa, pb),
            streamed=_streams(base_env, cand_env),
            control_ready=base2.ready,
        )
        control_check(
            res,
            base.ready,
            base2.ready,
            cand.ready,
            outdir,
            mode,
            _streams(base_env, cand_env),
        )
        if base_cache is not None and res["status"] == "PASS":
            base_cache.store(ckey, base.ready, base_runs, (pa, pb))
    finally:
        base.quit()
        cand.quit()
    res.update(
        mode=mode,
        model=model,
        ctx=ctx,
        prefill_nth=prefill_nth,
        base_env=base_env or {},
        cand_env=cand_env or {},
        base_tree=base_tree,
        cand_tree=cand_tree,
        wall_s=round(time.time() - t0, 1),
        settings={
            "base": base.ready.get("settings", {}),
            "cand": cand.ready.get("settings", {}),
        },  # every non-default setting each arm ran with
    )
    return res


def _measure_serial(
    spawn, kw, base_tree, cand_tree, model, mode, ctx, reps, steps, outdir, t0, base_env, cand_env, prefill_nth, base_cache=None, ckey=None
) -> dict:  # fmt: skip
    """The same measurement with one resident worker at a time. The arms are not interleaved, so a drifting machine is read through the
    control: base run twice (before and after the candidate) gives the process spread the comparison already subtracts."""
    runs: dict[str, list] = {}
    ready: dict[str, dict] = {}
    for name, tree, env in (
        ("base", base_tree, base_env),
        ("cand", cand_tree, cand_env),
        ("base2", base_tree, base_env),
    ):
        w = spawn(tree, model, mode, ctx, outdir / f"{mode}-{name}.log", **kw(env))
        try:
            runs[name] = []
            for i in range(reps):
                t = time.time()
                runs[name].append(w.timing(steps))
                # a streamed model's rep is a whole prefill from the SSD: say so, or gpuq reads a long silence as a stall
                print(
                    f"refequiv {mode} {name} rep {i + 1}/{reps}: {time.time() - t:.0f} s",
                    flush=True,
                )
            ready[name] = w.ready
        finally:
            w.quit()
    res = compare(
        ready["base"],
        ready["cand"],
        runs["base"],
        runs["cand"],
        proc_runs=(runs["base"], runs["base2"]),
        streamed=_streams(base_env, cand_env),
        control_ready=ready["base2"],
    )
    control_check(
        res,
        ready["base"],
        ready["base2"],
        ready["cand"],
        outdir,
        mode,
        _streams(base_env, cand_env),
    )
    if base_cache is not None and res["status"] == "PASS":
        base_cache.store(
            ckey, ready["base"], runs["base"], (runs["base"], runs["base2"])
        )
    res.update(
        mode=mode, model=model, ctx=ctx, prefill_nth=prefill_nth, serial=True,
        base_env=base_env or {}, cand_env=cand_env or {}, base_tree=base_tree, cand_tree=cand_tree,
        wall_s=round(time.time() - t0, 1),
        settings={"base": ready["base"].get("settings", {}), "cand": ready["cand"].get("settings", {})},
        peak_gb={n: r.get("peak_gb") for n, r in ready.items()},
    )  # fmt: skip
    return res


def describe(res: dict) -> str:
    h = res["host_us_per_round"]
    lines = [f"[{res['mode']}] {res['status']}"]
    for what, d in res["dispatch_trace"].items():
        if not isinstance(
            d,
            dict,
            # gpuq stamps device / execution_device into every nested dict of a job's output
        ):
            continue
        lines.append(td.describe(d, f"  {what} dispatch trace"))
    cc = res["call_counts"]
    lines.append(
        "  python calls per round: "
        + (
            "identical"
            if cc["equal"]
            else f"{cc['n_changed']} functions differ, e.g. {cc['changed']}"
        )
    )
    d = h["diff"]
    lines.append(
        f"  host us/round: base {h['base_median']:.0f} cand {h['cand_median']:.0f}, cand-base median {d['median']:+.1f} "
        f"[{d['lo']:+.1f}, {d['hi']:+.1f}] over {h['reps']} reps, threshold {h['threshold_us']:.1f} -> {h['verdict']}"
    )
    lines.append(
        f"  speed pairs: {'RUN' if res['speed_pairs'] else 'skip'} ({res['speed_pairs_reason']})"
    )
    return "\n".join(lines)


def completion_code(results: list[dict], modes: list[str]) -> int:
    """0: every requested mode PASS or ACCEPTED with a recorded exception reason.
    1: at least one FAIL. 2: incomplete, INCONCLUSIVE or unknown result.
    An ACCEPTED trace change still requests wall pairs; it is not trace identity.
    """
    if any(r.get("status") == "FAIL" for r in results):
        return 1
    if not modes or len(results) != len(set(modes)):
        return 2
    if {r.get("mode") for r in results} != set(modes):
        return 2
    return (
        0
        if all(
            r.get("status") == "PASS"
            or (
                r.get("status") == "ACCEPTED"
                and str(r.get("accepted_reason") or "").strip()
            )
            for r in results
        )
        else 2
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-tree", required=True)
    ap.add_argument("--cand-tree", required=True)
    ap.add_argument("--model", required=True, help="checkpoint directory")
    ap.add_argument(
        "--mode",
        action="append",
        choices=("mtp", "dflash", "default", "plain"),
        required=True,
    )
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--prefill-nth", type=int, default=1)
    ap.add_argument(
        "--serial", action="store_true", help="one worker resident at a time"
    )
    ap.add_argument(
        "--no-base-cache",
        action="store_true",
        help="measure the base live (default: a stored base of the same tree stands for it)",
    )
    ap.add_argument("--base-env", action="append", default=[], metavar="K=V")
    ap.add_argument("--cand-env", action="append", default=[], metavar="K=V")
    a = ap.parse_args(argv)
    envs = {
        n: dict(kv.split("=", 1) for kv in getattr(a, f"{n}_env"))
        for n in ("base", "cand")
    }
    results = []
    for mode in a.mode:
        r = measure(
            a.base_tree,
            a.cand_tree,
            a.model,
            mode,
            ctx=a.ctx,
            reps=a.reps,
            steps=a.steps,
            outdir=a.out.parent / (a.out.stem + "-logs"),
            base_env=envs["base"],
            cand_env=envs["cand"],
            prefill_nth=a.prefill_nth,
            base_cache=None if a.no_base_cache else BaseCache(),
            **cast(dict[str, Any], {"serial": True} if a.serial else {}),
        )
        accepted.apply(r)
        print(describe(r), flush=True)
        if r["status"] == "ACCEPTED":
            print(accepted.describe(r), flush=True)
        results.append(r)
        a.out.write_text(json.dumps(results, indent=1))
    return completion_code(results, a.mode)


if __name__ == "__main__":
    sys.exit(main())
