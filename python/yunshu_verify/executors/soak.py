"""``soak``: sustained mixed load against the served model for ``minutes``, judged fail closed.

Concurrent streamed chat requests (``concurrency`` workers) of four sizes (about 1K, 2K, 8K and 32K prompt tokens, drawn from
one shared reference text so the prefix cache is exercised), a share of client cancels (the stream is closed after a few
chunks), and follow-up turns of the worker's own conversation. The first four jobs cover every size, so the first minute
always holds every class. The schedule is seeded; the load itself is wall-clock.

Judged by the pure ``judge`` (no clock, no server), so each rule has a negative control in tests/unit/test_verify_long_soak_agent.py:

* zero 5xx;
* every reply is complete (a ``[DONE]``, a finish reason, no error event) or a clean refusal (the engine's memory refusal, by
  ``memory_ladder.classify``); a cancelled stream is not a reply; anything else FAILS;
* the p99 TTFT of each size class in the last part of the run is within ``ttft_factor`` of its first-minute p99 (a class with
  fewer than ``min_class`` samples in either part is not judged; if no class can be judged the verdict is INCONCLUSIVE);
* the server still answers one request after the load;
* memory after idle: Metal active (minus owned caches) and the process footprint (minus owned caches) within their slack of the
  post-load baseline; the allocator cache within ``cache_slack_gib``;
* no unowned memory growth over the soak: the memory-census holders with no Python owner, and the ledger's ``other`` growth,
  each within ``unowned_gib``.

Zero cancels, zero follow-ups or zero completes never PASS (INCONCLUSIVE, or FAIL when nothing completed).

    [cell.soak_mixed]
    kind = "soak"
    minutes = 10
"""

from __future__ import annotations

import contextlib
import json
import math
import random
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import cast

import httpx

from ..spec import Cell
from . import Ctx, Outcome, register
from . import _wire as w
from . import memory_ladder as ml
from .identity import facts

GIB = 1 << 30
SIZES = {
    "1k": 70,
    "2k": 140,
    "8k": 560,
    "32k": 2300,
}  # facts (about 1K, 2K, 8K and 32K tokens)
SLOWEST_N = 8
SIZE_ORDER = ["1k", "2k", "8k", "32k"]  # the first four jobs take each class once
WEIGHTS = {"1k": 4, "2k": 3, "8k": 2, "32k": 1}
TTFT_FLOOR_S = 0.05  # the first-minute p99 TTFT the growth ratio is taken from is never below this (timer noise on fast fakes)
KNOBS = {
    "minutes": 10.0,
    "concurrency": 4,
    "first_s": 60.0,
    "ttft_factor": 3.0,
    "min_first": 5,
    "min_class": 3,
    "min_first_class": 30,  # first-minute samples a class needs to be a baseline: 7-11 gave flaky FAILs in 6 27B runs, census flat (no leak)
    "cancel_p": 0.15,
    "followup_p": 0.3,
    "max_tokens": 64,
    "seed": 7,
    "idle_s": None,  # None: the engine's idle trim + 5 s (ml.idle_wait)
    "unowned_gib": 1.0,
    "idle_slack_gib": 1.5,
    "footprint_slack_gib": 2.0,
    "cache_slack_gib": 4.0,
    "timeout": 900.0,
}
COMPLETE, REFUSAL, CANCELLED = "complete", "refusal", "cancelled"


def validate(cell: Cell) -> None:
    for k in KNOBS:
        if k in cell.params and not isinstance(cell.params[k], (int, float)):
            raise ValueError(f"{k} must be a number")
    if (
        float(cell.params.get("minutes", 10)) <= 0
        or int(cell.params.get("concurrency", 4)) < 1
    ):
        raise ValueError("minutes must be positive and concurrency at least 1")
    if not (
        0 <= float(cell.params.get("cancel_p", 0.15)) <= 1
        and 0 <= float(cell.params.get("followup_p", 0.3)) <= 1
    ):
        raise ValueError("cancel_p and followup_p are probabilities")


def schedule(seed: int):
    """The job plan, seeded and endless: the first four jobs take each size class once, the rest are drawn by weight."""
    rng = random.Random(seed)
    names = list(WEIGHTS)
    weights = [WEIGHTS[n] for n in names]
    i = 0
    while True:
        size = SIZE_ORDER[i] if i < len(SIZE_ORDER) else rng.choices(names, weights)[0]
        yield {
            "i": i,
            "size": size,
            "draw": rng.random(),
            "cut_after": rng.randint(2, 12),
            "follow": rng.random(),
        }
        i += 1


def classify_reply(
    status: int | None, text: str, err, complete: bool, timeout: bool = False
) -> str:
    """One record's outcome: complete, refusal, 5xx, timeout, transport, incomplete or http_<code> (a cancel is decided by the caller)."""
    if timeout:
        return "timeout"
    if status is None:
        return "transport"
    if status >= 500:
        return "5xx"
    if status != 200 or err is not None:
        return (
            REFUSAL if ml.classify(status, text, err) == "refusal" else f"http_{status}"
        )
    return COMPLETE if complete else "incomplete"


def pct99(values: list[float]) -> float | None:
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(0.99 * len(s)) - 1)]


def judge(
    records: list[dict],
    mem: dict,
    p: dict,
    elapsed_s: float,
    requested_s: float,
    final_ok: bool,
) -> tuple[str, list[str], dict]:
    """(status, reasons, evidence) of one soak. ``mem`` holds the start, idle, census and final-census readings."""
    bad: list[str] = []
    notes: list[str] = []
    counts: dict[str, int] = {}
    for r in records:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    ev: dict = {
        "requests": len(records),
        "outcomes": counts,
        "elapsed_s": round(elapsed_s, 1),
    }
    if elapsed_s < requested_s:
        bad.append(f"the soak ended after {elapsed_s:.0f} s of its {requested_s:.0f} s")
    if counts.get("5xx"):
        bad.append(f"{counts['5xx']} HTTP 5xx answer(s) during the soak")
    broken = {
        k: v
        for k, v in counts.items()
        if k not in (COMPLETE, REFUSAL, CANCELLED, "5xx")
    }
    if broken:
        bad.append(f"replies that were neither complete nor a clean refusal: {broken}")
    if not counts.get(COMPLETE):
        bad.append("no request completed")
    if not final_ok:
        bad.append("the server did not answer one request after the soak")
    kinds = {"fresh": 0, "followup": 0, "cancel": 0}
    for r in records:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    ev["kinds"] = kinds
    if not kinds.get("cancel"):
        notes.append("no cancel was sent: the cancel path is not exercised")
    if not kinds.get("followup"):
        notes.append("no follow-up turn was sent")  # zero follow-ups is never PASS
    # TTFT: each size class, first minute against the rest of the run
    first = [
        r for r in records if r["t"] < float(p["first_s"]) and r.get("ttft") is not None
    ]
    later = [
        r
        for r in records
        if r["t"] >= float(p["first_s"]) and r.get("ttft") is not None
    ]
    ttft: dict = {}
    judged = 0
    for size in SIZE_ORDER:
        a = [r["ttft"] for r in first if r["size"] == size]
        b = [r["ttft"] for r in later if r["size"] == size]
        ttft[size] = {
            "first_n": len(a),
            "later_n": len(b),
            "first_p99_s": _r(pct99(a)),
            "later_p99_s": _r(pct99(b)),
        }
        if len(a) < int(p["min_first_class"]) and len(b) >= int(p["min_class"]):
            ttft[size]["verdict"] = "insufficient baseline"
            continue
        if len(a) >= int(p["min_class"]) and len(b) >= int(p["min_class"]):
            judged += 1
            if cast("float", pct99(b)) > float(p["ttft_factor"]) * max(
                cast("float", pct99(a)), TTFT_FLOOR_S
            ):  # a first minute of microseconds is noise, not a base
                bad.append(
                    f"{size} p99 TTFT {pct99(b):.2f} s after the first minute is over {p['ttft_factor']}x the first minute's {pct99(a):.2f} s"
                )
    ev["ttft_p99"] = ttft
    # the slowest first tokens with their start time, size, kind and cache hit: a tail is read from these rows, not guessed
    ev["slowest_ttft"] = [
        {k: r.get(k) for k in ("t", "size", "kind", "ttft", "wall", "cached")}
        for r in sorted(
            (r for r in records if r.get("ttft") is not None),
            key=lambda r: -r["ttft"],
        )[:SLOWEST_N]
    ]
    if len(first) < int(p["min_first"]):
        notes.append(f"only {len(first)} first-minute samples (need {p['min_first']})")
    if not judged:
        notes.append(
            "no size class has enough samples in both parts of the run to compare TTFT"
        )
    # memory
    start, idle = mem["start"], mem["idle"]
    owned_growth = max(0, idle["retained"] - start["retained"])
    excess_active = (idle["active"] - start["active"] - owned_growth) / GIB
    excess_fp = (idle["footprint"] - start["footprint"] - owned_growth) / GIB
    cache_growth = (idle["cache"] - start["cache"]) / GIB
    other_growth = (idle["other"] - start["other"]) / GIB
    unowned = mem["census_unowned_gib"] - mem.get(
        "start_census_gib", 0.0
    )  # growth of the holders with no Python owner
    ev.update(
        idle_excess_active_gib=round(excess_active, 2),
        idle_excess_footprint_gib=round(excess_fp, 2),
        idle_cache_growth_gib=round(cache_growth, 2),
        unowned_ledger_growth_gib=round(other_growth, 2),
        unowned_census_growth_gib=round(unowned, 2),
    )
    if excess_active > float(p["idle_slack_gib"]):
        bad.append(
            f"idle: Metal active {excess_active:.2f} GiB above the start beyond owned caches (limit {p['idle_slack_gib']})"
        )
    if excess_fp > float(p["footprint_slack_gib"]):
        bad.append(
            f"idle: process footprint {excess_fp:.2f} GiB above the start beyond owned caches (limit {p['footprint_slack_gib']})"
        )
    if cache_growth > float(p["cache_slack_gib"]):
        bad.append(
            f"idle: the allocator cache holds {cache_growth:.2f} GiB more than at the start (limit {p['cache_slack_gib']})"
        )
    if unowned > float(p["unowned_gib"]):
        bad.append(
            f"census: {unowned:.2f} GiB more arrays held by no Python owner after the soak than at its start (limit {p['unowned_gib']})"
        )
    if other_growth > float(p["unowned_gib"]):
        bad.append(
            f"ledger: unowned ('other') memory grew {other_growth:.2f} GiB over the soak (limit {p['unowned_gib']})"
        )
    ev["notes"] = notes
    if bad:
        return "FAIL", bad, ev
    if notes or not judged:
        return "INCONCLUSIVE", notes or ["the run is too thin to judge"], ev
    return "PASS", [], ev


def _r(v):
    return None if v is None else round(v, 3)


def one(
    ctx: Ctx, job: dict, messages: list[dict], p: dict, t_origin: float
) -> tuple[dict, list[dict] | None]:
    """One streamed request. Returns (record, the conversation to keep when the reply completed)."""
    cancel = job["draw"] < float(p["cancel_p"])
    body = {
        "model": ctx.vars["model"],
        "messages": messages,
        "max_tokens": int(p["max_tokens"]),
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        **w.thinking_off(ctx.notes["card"]),
    }
    rec = {
        "t": 0.0,
        "size": job["size"],
        "kind": "cancel" if cancel else "followup" if len(messages) > 1 else "fresh",
        "ttft": None,
        "outcome": None,
        "cached": None,
        "wall": None,
    }
    t0 = time.monotonic()
    rec["t"] = round(t0 - t_origin, 3)
    text, err, status, done, finish, got, timeout = (
        "",
        None,
        None,
        False,
        None,
        0,
        False,
    )
    try:
        with ctx.client.stream(
            "POST", w.CHAT, json=body, timeout=float(p["timeout"])
        ) as r:
            status = r.status_code
            if status != 200:
                text = r.read().decode("utf-8", "replace")
                with contextlib.suppress(ValueError):
                    err = json.loads(text)
            else:
                for line in r.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    ev = json.loads(data)
                    if "error" in ev:
                        err = ev
                    usage = ev.get("usage") or {}
                    if usage:
                        rec["cached"] = int(
                            (usage.get("prompt_tokens_details") or {}).get(
                                "cached_tokens"
                            )
                            or 0
                        )
                    for ch in ev.get("choices") or []:
                        d = ch.get("delta") or {}
                        piece = (d.get("content") or "") + (
                            d.get("reasoning_content") or ""
                        )
                        if piece:
                            got += 1
                            text += piece
                            if rec["ttft"] is None:
                                rec["ttft"] = round(time.monotonic() - t0, 3)
                        finish = ch.get("finish_reason") or finish
                    if cancel and got >= int(job["cut_after"]):
                        break  # the client cancels: closing the stream is the cancel
    except httpx.TimeoutException:
        timeout = True
    except httpx.TransportError:
        status = None
    rec["wall"] = round(time.monotonic() - t0, 3)
    if cancel and status == 200 and not done:
        rec["outcome"] = CANCELLED
        return rec, None
    rec["outcome"] = classify_reply(
        status, text, err, done and finish is not None, timeout
    )
    if rec["outcome"] == COMPLETE:
        return rec, messages + [{"role": "assistant", "content": text}]
    return rec, None


def run(cell: Cell, ctx: Ctx) -> Outcome | None:
    k = {**KNOBS, **{x: cell.params[x] for x in KNOBS if x in cell.params}}
    card = w.card(ctx)
    ctx.notes["card"] = card
    start = ml.settled_snapshot(
        ctx,
        ml.idle_wait(k),
        {
            "messages": w.messages("Reply with one word: ok."),
            "max_tokens": 8,
            **w.thinking_off(card),
        },
    )  # measured like the idle snapshot below
    start_census = ml.census_unowned_gib(ctx)[0]
    requested = float(k["minutes"]) * 60
    jobs_iter = schedule(int(k["seed"]))
    lock = threading.Lock()
    records: list[dict] = []
    t_origin = time.monotonic()
    deadline = t_origin + requested

    def next_job():
        with lock:
            if time.monotonic() >= deadline:
                return None
            return next(jobs_iter)

    def texts(job: dict) -> list[dict]:
        n = SIZES[job["size"]]
        q = f"Reference notes. Question: which ledger volume is on shelf {max(1, n // 2)}? Answer with the number."
        return w.messages(facts(n) + "\n" + q)

    def worker():
        history = None
        while True:
            job = next_job()
            if job is None:
                return
            follow = history is not None and job["follow"] < float(k["followup_p"])
            msgs = (
                (
                    history
                    + [{"role": "user", "content": "Repeat the shelf number only."}]
                )
                if follow
                else texts(job)
            )
            rec, conv = one(ctx, job, msgs, k, t_origin)
            with lock:
                records.append(rec)
            history = conv if conv is not None and len(conv) <= 8 else None

    with ThreadPoolExecutor(max_workers=int(k["concurrency"])) as ex:
        for f in [ex.submit(worker) for _ in range(int(k["concurrency"]))]:
            f.result()
    elapsed = time.monotonic() - t_origin
    final = one(
        ctx,
        {"i": -1, "size": "1k", "draw": 1.0, "cut_after": 0, "follow": 1.0},
        texts({"size": "1k"}),
        k,
        time.monotonic(),
    )[0]  # draw 1.0: never a cancel
    final_ok = final["outcome"] == COMPLETE
    time.sleep(ml.idle_wait(k))
    idle = ml.snapshot(ctx)
    unowned, top = ml.census_unowned_gib(ctx)
    status, reasons, evidence = judge(
        records,
        {
            "start": start,
            "idle": idle,
            "census_unowned_gib": unowned,
            "start_census_gib": start_census,
        },
        k,
        elapsed,
        requested,
        final_ok,
    )
    evidence["census_top"] = top
    metrics = [
        {"name": "soak_requests", "value": len(records), "unit": "n", "kind": "soak"},
        {
            "name": "soak_idle_excess_gib",
            "value": evidence.get("idle_excess_active_gib"),
            "unit": "GiB",
            "kind": "memory",
        },
        {
            "name": "soak_unowned_growth_gib",
            "value": round(unowned - start_census, 3),
            "unit": "GiB",
            "kind": "memory",
        },
    ]
    return Outcome(status, reasons, metrics, evidence)


register("soak", run, validate)
