"""GPU cost table of the verification queue, from the gpuq job files: where the GPU minutes of a day went.

Rows are (gate kind, model); columns are jobs, GPU minutes by outcome (done / failed / cancelled / other), queue wait, and the
minutes spent re-measuring a tree that an earlier job already measured (the base arm of an A/B or refequiv, estimated from the
structure of the gate: refequiv runs base, candidate and a base control, an A/B runs base and candidate). Failure causes are read
from the job log's last lines and ranked. A job is *superseded* when it was cancelled and a later job of the same (kind, model)
was submitted after it (a newer head replaced it). Nothing here measures anything: it reads what gpuq recorded.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import paths

# the share of a job's run time that re-measures an already-measured tree (the base and its control), by gate kind
BASE_SHARE = {"refequiv": 2 / 3, "ab": 1 / 2, "yv": 0.0}

KINDS = (
    ("refequiv", re.compile(r"refequiv")),
    ("ab", re.compile(r"(^|-)ab-|-ab-")),
    ("fullcmp", re.compile(r"fullcmp")),
    ("yv", re.compile(r"^verify-")),
    ("seeded/pin", re.compile(r"seeded|apcmedia|apcmv|boundary|f24|omni")),
    ("speed/dense", re.compile(r"dense[18]|speed|conc")),
)

CAUSES = (
    ("prefill dispatch trace differs", re.compile(r"trace: DIFFERENT")),
    (
        "server not ready / load failed",
        re.compile(r"not ready after|load failed|cannot be served"),
    ),
    ("stalled (no output)", re.compile(r"stalled|no output for")),
    ("timeout", re.compile(r"timed out|timeout")),
    ("cell failed", re.compile(r"FAILED:|cell \S+ FAIL|\] FAIL")),
    (
        "out of memory",
        re.compile(r"MemoryError|out of memory|OOM|Insufficient Memory|kIOGPU"),
    ),
    ("cancelled by owner", re.compile(r"cancelled")),
    (
        "host not quiet (foreign CPU holders)",
        re.compile(r"% foreign, holders|holders: "),
    ),
)


def kind_of(label: str) -> str:
    for name, rx in KINDS:
        if rx.search(label):
            return name
    return "other"


def model_of(label: str, model_ids: list[str]) -> str:
    low = label.lower()
    for m in sorted(model_ids, key=len, reverse=True):
        if m.lower() in low:
            return m
    return "-"


def _cause(log_dir: Path, job: dict) -> str:
    """The reason a job failed. gpuq's own closing lines are dropped first (they never name a cause and made the last lines of every log
    look alike); a job whose output matches no known cause still carries the last line it printed, never a bare return code."""
    p = log_dir / f"{job['id']}.log"
    try:
        text = p.read_text(errors="replace")[-12000:]
    except OSError:
        return "no log"
    lines = [
        ln for ln in text.splitlines() if ln.strip() and not ln.startswith("gpuq:")
    ]
    tail = "\n".join(lines[-80:])
    for name, rx in CAUSES:
        if rx.search(tail):
            return name
    exc = re.findall(r"^([A-Za-z_.]*(?:Error|Exception|Exit)\b[^\n]{0,50})", tail, re.M)
    if exc:
        return exc[-1]
    last = lines[-1].strip()[:90] if lines else "empty log"
    return f"rc={job.get('rc')}, last output: {last}"


def load_jobs(gpuq_dir: Path, day: str) -> list[dict]:
    out = []
    for f in sorted([*(gpuq_dir / "jobs").glob(f"{day}-*.json"), *(gpuq_dir / "jobs" / "archive").glob(f"{day}-*.json")]):
        try:
            d = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        out.append(d)
    return out


def minutes(job: dict) -> tuple[float, float]:
    """(run minutes without pauses, wait minutes)."""
    sub, st, en = job.get("submitted"), job.get("started"), job.get("ended")
    if not (sub and st):
        return 0.0, 0.0
    wait = max(0.0, st - sub) / 60
    if not en:
        return 0.0, wait
    paused = sum(
        float(p.get("seconds", 0) or 0)
        for p in job.get("pauses") or []
        if isinstance(p, dict)
    )
    return max(0.0, en - st - paused) / 60, wait


def line_of(job: dict) -> str:
    """Who submitted a job: its YV_LINE (branch), else GPUQ_OWNER, else the snapshot / cwd directory name (same rule as `gpuq status`)."""
    env = job.get("env") if isinstance(job.get("env"), dict) else {}
    return (
        env.get("YV_LINE")
        or env.get("GPUQ_OWNER")
        or Path(job.get("cwd") or "?").name
        or "?"
    )


def by_line(jobs: list[dict]) -> dict[str, dict[str, float]]:
    """Per submitting line: jobs, useful GPU-min (done with rc 0), failed, cancelled, other (running or unfinished), and the useful share."""
    out: dict[str, dict[str, float]] = defaultdict(
        lambda: {"jobs": 0, "useful": 0.0, "failed": 0.0, "cancelled": 0.0, "other": 0.0}
    )
    for j in jobs:
        r = out[line_of(j)]
        run, _ = minutes(j)
        state = j.get("state")
        r["jobs"] += 1
        if state == "done" and j.get("rc") in (0, None):
            r["useful"] += run
        elif state in ("failed", "stalled") or (state == "done"):
            r["failed"] += run
        elif state == "cancelled":
            r["cancelled"] += run
        else:
            r["other"] += run
    for r in out.values():
        tot = r["useful"] + r["failed"] + r["cancelled"] + r["other"]
        r["useful_share"] = r["useful"] / tot if tot else 0.0
    return dict(sorted(out.items(), key=lambda kv: -(kv[1]["useful"] + kv[1]["failed"] + kv[1]["cancelled"] + kv[1]["other"])))


def table(jobs: list[dict], log_dir: Path, model_ids: list[str]) -> dict[str, Any]:
    rows: dict[tuple[str, str], dict] = defaultdict(
        lambda: {
            "jobs": 0,
            "done": 0.0,
            "failed": 0.0,
            "cancelled": 0.0,
            "other": 0.0,
            "wait": 0.0,
            "base_remeasured": 0.0,
            "n_failed": 0,
            "n_cancelled": 0,
            "n_superseded": 0,
        }
    )
    causes: Counter[str] = Counter()
    cause_min: Counter[str] = Counter()
    submitted: dict[tuple[str, str], list[tuple[float, str]]] = defaultdict(list)
    for j in jobs:
        key = (kind_of(j.get("label", "")), model_of(j.get("label", ""), model_ids))
        submitted[key].append((j.get("submitted") or 0.0, j["id"]))
    for j in jobs:
        label = j.get("label", "")
        key = (kind_of(label), model_of(label, model_ids))
        r = rows[key]
        run, wait = minutes(j)
        state = j.get("state")
        r["jobs"] += 1
        r["wait"] += wait
        if state == "done" and j.get("rc") == 0:
            r["done"] += run
            r["base_remeasured"] += run * BASE_SHARE.get(key[0], 0.0)
        elif state in ("failed", "stalled") or (
            state == "done" and j.get("rc") not in (0, None)
        ):
            r["failed"] += run
            r["n_failed"] += 1
            c = _cause(log_dir, j)
            causes[c] += 1
            cause_min[c] += run
        elif state == "cancelled":
            r["cancelled"] += run
            r["n_cancelled"] += 1
            if any(t > (j.get("submitted") or 0.0) for t, _ in submitted[key]):
                r["n_superseded"] += 1
        else:
            r["other"] += run
    total = {
        k: sum(r[k] for r in rows.values())
        for k in (
            "jobs",
            "done",
            "failed",
            "cancelled",
            "other",
            "wait",
            "base_remeasured",
            "n_failed",
            "n_cancelled",
            "n_superseded",
        )
    }
    return {
        "lines": by_line(jobs),
        "rows": {
            f"{k[0]} | {k[1]}": v
            for k, v in sorted(
                rows.items(),
                key=lambda kv: -(kv[1]["done"] + kv[1]["failed"] + kv[1]["cancelled"]),
            )
        },
        "total": total,
        "causes": [
            (c, causes[c], round(cause_min[c], 1)) for c, _ in causes.most_common()
        ],
    }


def render(t: dict[str, Any], day: str) -> str:
    tot = t["total"]
    gpu = tot["done"] + tot["failed"] + tot["cancelled"] + tot["other"]
    pct = lambda x: f"{100 * x / gpu:.0f}%" if gpu else "-"  # noqa: E731
    lines = [
        f"# GPU cost, jobs of {day}",
        "",
        f"{tot['jobs']:.0f} jobs, {gpu:.0f} GPU-min: done {tot['done']:.0f} ({pct(tot['done'])}), failed {tot['failed']:.0f} ({pct(tot['failed'])}, "
        f"{tot['n_failed']:.0f} jobs), cancelled {tot['cancelled']:.0f} ({tot['n_cancelled']:.0f} jobs, {tot['n_superseded']:.0f} superseded by a newer job of the same gate and model), "
        f"other {tot['other']:.0f}. Queue wait summed {tot['wait']:.0f} min. Base re-measurement inside successful gates (estimated from their structure): "
        f"{tot['base_remeasured']:.0f} GPU-min ({pct(tot['base_remeasured'])}).",
        "",
        "| gate | model | jobs | done | failed | cancelled | wait | base re-measured |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in t["rows"].items():
        k, m = name.split(" | ")
        lines.append(
            f"| {k} | {m} | {r['jobs']} | {r['done']:.0f} | {r['failed']:.0f} | {r['cancelled']:.0f} | {r['wait']:.0f} | {r['base_remeasured']:.0f} |"
        )
    lines += [
        "",
        "By submitting line (YV_LINE, else GPUQ_OWNER, else tree directory), GPU-min:",
        "",
        "| line | jobs | useful | failed | cancelled | other | useful share |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in t.get("lines", {}).items():
        lines.append(
            f"| {name} | {r['jobs']:.0f} | {r['useful']:.0f} | {r['failed']:.0f} | {r['cancelled']:.0f} | {r['other']:.0f} | {100 * r['useful_share']:.0f}% |"
        )
    lines += ["", "Failure causes (jobs, GPU-min):", ""]
    lines += [f"- {c}: {n} jobs, {m:.0f} min" for c, n, m in t["causes"]]
    return "\n".join(lines) + "\n"


def day_ledger(jobs: list[dict]) -> dict[str, float]:
    """One day's GPU-min by purpose: ``useful`` (done, rc 0, minus the base re-measure share of its gate), ``remeasure`` (that share: the base
    arm / control of a gate that an earlier job already measured), ``failed`` (failed or stalled), ``cancelled``, ``other`` (still running)."""
    out = {"jobs": 0, "useful": 0.0, "remeasure": 0.0, "failed": 0.0, "cancelled": 0.0, "other": 0.0}
    for j in jobs:
        run, _ = minutes(j)
        state = j.get("state")
        out["jobs"] += 1
        if state == "done" and j.get("rc") in (0, None):
            share = BASE_SHARE.get(kind_of(j.get("label", "")), 0.0)
            out["remeasure"] += run * share
            out["useful"] += run * (1 - share)
        elif state in ("failed", "stalled", "done"):
            out["failed"] += run
        elif state == "cancelled":
            out["cancelled"] += run
        else:
            out["other"] += run
    return out


def ledger(gpuq_dir: Path, days: int = 7) -> dict[str, dict[str, float]]:
    """The last ``days`` days that have jobs (job ids start with MMDD), oldest first, each as ``day_ledger``."""
    names = {
        f.name[:4]
        for d in (gpuq_dir / "jobs", gpuq_dir / "jobs" / "archive")
        for f in d.glob("*-*.json")
    }
    return {d: day_ledger(load_jobs(gpuq_dir, d)) for d in sorted(names)[-days:]}


def render_ledger(led: dict[str, dict[str, float]]) -> str:
    """The waste made visible: every day's GPU-min split useful / re-measure / failed / cancelled, with the wasted share."""
    rows = [
        "| day | jobs | GPU-min | useful | re-measure (est.) | failed | cancelled | other | wasted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for d, r in led.items():
        tot = r["useful"] + r["remeasure"] + r["failed"] + r["cancelled"] + r["other"]
        waste = r["remeasure"] + r["failed"] + r["cancelled"]
        rows.append(
            f"| {d} | {r['jobs']:.0f} | {tot:.0f} | {r['useful']:.0f} | {r['remeasure']:.0f} | {r['failed']:.0f} | "
            f"{r['cancelled']:.0f} | {r['other']:.0f} | {100 * waste / tot if tot else 0:.0f}% |"
        )
    return "\n".join(rows) + "\n"


def gpu_idle(jobs: list[dict], now: float, min_idle_s: float = 600.0) -> dict | None:
    """The GPU_IDLE finding for a watcher: the M5 ran nothing for ``min_idle_s`` while jobs are waiting (never-admitted work), else None."""
    if any(j.get("state") == "running" for j in jobs):
        return None
    pending = [j for j in jobs if j.get("state") == "pending"]
    ended = [j["ended"] for j in jobs if j.get("ended") and j.get("started")]
    idle = now - max(ended) if ended else float("inf")
    if not pending or idle < min_idle_s:
        return None
    oldest = min(pending, key=lambda j: j.get("submitted") or now)
    return {
        "idle_min": round(idle / 60, 1),
        "pending": len(pending),
        "oldest": oldest.get("id"),
        "oldest_wait_min": round((now - (oldest.get("submitted") or now)) / 60),
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    from .sources.models import load_catalog

    ap = argparse.ArgumentParser(prog="yunshu-verify costs", description=__doc__)
    ap.add_argument(
        "--day", help="MMDD prefix of the job ids (default: the latest day with jobs)"
    )
    ap.add_argument("--json", action="store_true")
    ap.add_argument(
        "--idle",
        action="store_true",
        help="print GPU_IDLE (exit 1) when the GPU ran nothing for 10 min while jobs wait; for the lead's line watcher",
    )
    ap.add_argument(
        "--ledger",
        type=int,
        nargs="?",
        const=7,
        metavar="DAYS",
        help="per-day GPU-min by purpose (useful / re-measure / failed / cancelled) for the last DAYS days (default 7)",
    )
    ap.add_argument("--gpuq-dir", default=None)
    ap.add_argument(
        "--publish",
        action="store_true",
        help="also write <results>/digests/costs-<day>.md",
    )
    a = ap.parse_args(argv)
    import os

    gq = Path(a.gpuq_dir or os.environ.get("GPUQ_DIR") or paths.GPUQ_DIR_DEFAULT)
    if a.ledger:
        led = ledger(gq, a.ledger)
        print(json.dumps(led, indent=1) if a.json else render_ledger(led))
        return 0
    if a.idle:
        import time

        every = [
            json.loads(f.read_text())
            for f in (gq / "jobs").glob("*.json")
            if f.stat().st_mtime > time.time() - 3 * 86400
        ]
        ev = gpu_idle(every, time.time())
        print("GPU_IDLE " + json.dumps(ev) if ev else "gpu busy or nothing waiting")
        return 1 if ev else 0
    day = a.day or max(p.name[:4] for p in (gq / "jobs").glob("*-*.json"))
    jobs = load_jobs(gq, day)
    t = table(jobs, gq / "logs", [r["id"] for r in load_catalog()])
    text = render(t, day)
    print(json.dumps(t, indent=1) if a.json else text)
    if a.publish:
        from . import digest

        out = paths.RESULTS / digest.QUEUE_DIR
        out.mkdir(parents=True, exist_ok=True)
        (out / f"costs-{day}.md").write_text(text)
    return 0
