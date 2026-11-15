"""Is a session's prompt-cold request the same as a fresh process's first request? (DESIGN 2.2, measured, not assumed.)

A speed cell that runs inside a long session is only a stand-in for "the first request after starting the server" when
the two agree on TTFT (within the noise of the process-cold samples) and on the tokens. This module measures both on a
real model: ``reps`` fresh servers, each timing one fixed prompt three ways, in this order:

* ``process``: the server's first request (process-cold);
* ``session``: after an unrelated warm-up request and a clear of every cache tier (prompt-cold by clearing);
* ``nonce``: the same text behind a new nonce prefix, no clear (prompt-cold by a prefix no tier can hold).

Every request is streamed; TTFT is the time to the first generated token as the client sees it, and decode speed is
the token rate after it. The greedy tokens of ``process`` and ``session`` must be identical. The verdict is data:
``holds`` is true only when the median session TTFT is within ``max(5 %, half the spread of the process samples)`` of
the median process TTFT, and the nonce one likewise; otherwise the speed cells keep one fresh process per variant.

Runs as one GPU-queue job (``yunshu-verify cold-ab``); the worker side writes events to a file the queue owns.
"""

from __future__ import annotations

import statistics
import uuid
from collections.abc import Callable
from pathlib import Path

from .executors import Ctx
from .executors._wire import timed_stream
from .executors.identity import clear_all_tiers, facts
from .target import Server

TOL_REL = 0.05


def _prompt(n_facts: int, nonce: str | None) -> str:
    head = f"[session {nonce}] " if nonce else ""
    return head + facts(n_facts) + "\nQuestion: which ledger volume is on shelf 12?"


def sample(entry: dict, model_dir: Path, log: Path, n_facts: int) -> dict:
    """One fresh server: the three timings. The server is killed on exit."""
    srv = Server(model_dir, {}, log)
    try:
        load_s = srv.wait_ready()
        c = srv.client()
        m = srv.model_id
        out: dict = {"load_s": load_s}
        out["process"] = timed_stream(c, m, _prompt(n_facts, None))
        timed_stream(c, m, "Say hello in one short sentence.")  # unrelated warm-up
        clear_all_tiers(Ctx(client=c))
        out["session"] = timed_stream(c, m, _prompt(n_facts, None))
        out["nonce"] = timed_stream(c, m, _prompt(n_facts, uuid.uuid4().hex[:12]))
        return out
    finally:
        srv.stop()


def verdict(samples: list[dict]) -> dict:
    """Pure judgement of the samples: the numbers behind ``holds`` and the problems that make it false."""
    proc = [s["process"]["ttft_s"] for s in samples]
    med = statistics.median(proc)
    half = (max(proc) - min(proc)) / 2
    band = max(TOL_REL * med, half)
    res: dict = {"process_ttft_s": proc, "band_s": band, "problems": []}
    for k in ("session", "nonce"):
        v = [s[k]["ttft_s"] for s in samples]
        res[f"{k}_ttft_s"] = v
        d = statistics.median(v) - med
        res[f"{k}_delta_s"] = d
        if abs(d) > band:
            res["problems"].append(
                f"{k} TTFT median differs from process-cold by {d:+.3f} s (band {band:.3f} s)"
            )
        if any(s[k]["cached"] for s in samples):
            res["problems"].append(
                f"{k}: a request reported cached_tokens > 0, so it was not cold"
            )
    for s in samples:
        if s["process"]["tokens"] != s["session"]["tokens"]:
            res["problems"].append("process-cold and session-cold tokens differ")
            break
    res["decode_tps"] = {
        k: statistics.median(s[k]["decode_tps"] for s in samples)
        for k in ("process", "session", "nonce")
    }
    res["holds"] = not res["problems"]
    return res


def worker(
    entry: dict,
    model_dir: Path,
    emit: Callable[[dict], None],
    *,
    run_id: str,
    log_root: Path,
    reps: int = 3,
    n_facts: int = 240,
) -> dict:
    samples = []
    for i in range(reps):
        samples.append(
            sample(entry, model_dir, log_root / f"coldab-{run_id}-{i}.log", n_facts)
        )
    v = verdict(samples)
    sid = f"{run_id}/{entry['id']}/coldab"
    emit({"t": "session", "session_id": sid, "run_id": run_id, "model": entry["id"], "cfg_hash": "coldab",
          "loads": reps, "reloads": 0, "load_s": round(statistics.median(s["load_s"] for s in samples), 2),
          "status": "done"})  # fmt: skip
    base = {
        "run_id": run_id,
        "session_id": sid,
        "model": entry["id"],
        "variant": "default",
    }
    emit({"t": "cell", **base, "cell_id": "cold_ab_ttft", "status": "PASS" if v["holds"] else "FAIL",
          "reasons": v["problems"], "wall_s": 0.0})  # fmt: skip
    for name, val, unit in (
        ("process_ttft_median_s", statistics.median(v["process_ttft_s"]), "s"),
        ("session_ttft_median_s", statistics.median(v["session_ttft_s"]), "s"),
        ("nonce_ttft_median_s", statistics.median(v["nonce_ttft_s"]), "s"),
        ("band_s", v["band_s"], "s"),
        *((f"{k}_decode_tps", t, "tok/s") for k, t in v["decode_tps"].items()),
    ):
        emit({"t": "metric", "run_id": run_id, "cell_id": "cold_ab_ttft", "name": name, "value": round(val, 4),
              "unit": unit, "n": reps, "kind": "timing"})  # fmt: skip
    emit({"t": "complete", "complete": True, "run_id": run_id, "evidence": v})
    return v
