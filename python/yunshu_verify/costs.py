"""GPU cost table of the verification queue, from the gpuq job files: where the GPU minutes of a day went.

Rows are (gate kind, model); columns are jobs, GPU minutes by outcome (done / failed / cancelled / other), queue wait, and the
minutes spent re-measuring a tree that an earlier job already measured (the base arm of an A/B or refequiv, estimated from the
structure of the gate: refequiv runs base, candidate and a base control, an A/B runs base and candidate). Failure causes are read
from the job log's last lines and ranked. A job is *superseded* when it was cancelled and a later job of the same (kind, model)
was submitted after it (a newer head replaced it). Nothing here measures anything: it reads what gpuq recorded.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, cast

from . import paths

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
        return cast(str, exc[-1])
    last = lines[-1].strip()[:90] if lines else "empty log"
    return f"rc={job.get('rc')}, last output: {last}"


def load_jobs(gpuq_dir: Path, day: str) -> list[dict]:
    out = []
    for f in sorted(
        [
            *(gpuq_dir / "jobs").glob(f"{day}-*.json"),
            *(gpuq_dir / "jobs" / "archive").glob(f"{day}-*.json"),
        ]
    ):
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
    env = (
        cast("dict[str, Any]", job.get("env"))
        if isinstance(job.get("env"), dict)
        else {}
    )
    return (
        env.get("YV_LINE")
        or env.get("GPUQ_OWNER")
        or Path(job.get("cwd") or "?").name
        or "?"
    )


def by_line(jobs: list[dict]) -> dict[str, dict[str, float]]:
    """Per submitting line: jobs, useful GPU-min (done with rc 0), failed, cancelled, other (running or unfinished), and the useful share."""
    out: dict[str, dict[str, float]] = defaultdict(
        lambda: {
            "jobs": 0,
            "useful": 0.0,
            "failed": 0.0,
            "cancelled": 0.0,
            "other": 0.0,
        }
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
    return dict(
        sorted(
            out.items(),
            key=lambda kv: (
                -(
                    kv[1]["useful"]
                    + kv[1]["failed"]
                    + kv[1]["cancelled"]
                    + kv[1]["other"]
                )
            ),
        )
    )


def table(
    jobs: list[dict], log_dir: Path, model_ids: list[str], results: Path | None = None
) -> dict[str, Any]:
    idx = arm_index(results)
    seen: dict = {}
    jobs = sorted(jobs, key=lambda j: j.get("started") or j.get("submitted") or 0.0)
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
            r["base_remeasured"] += _split(j, idx, seen)[2]
        elif is_failure(j):
            r["failed"] += run
            r["n_failed"] += 1
            c = _cause(log_dir, j)
            causes[c] += 1
            cause_min[c] += run  # type: ignore[assignment]  # durations are floats; Counter's value type is int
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
        f"other {tot['other']:.0f}. Queue wait summed {tot['wait']:.0f} min. Re-measurement inside successful gates (a reference arm or paired job an earlier run had already measured, exact): "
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


# arm names that are the reference side of a comparison (base, basepin, basectl)
BASE_ARMS = ("base",)


def _arm_seconds(events: Path) -> dict[str, float]:
    """Seconds per arm of one job: the session load times plus the cell wall times its events record."""
    out: dict[str, float] = defaultdict(float)
    try:
        lines = events.read_text().splitlines()
    except OSError:
        return {}
    for ln in lines:
        try:
            e = json.loads(ln)
        except ValueError:
            continue
        if e.get("t") == "session" and isinstance(e.get("load_s"), (int, float)):
            out[str(e.get("arm"))] += float(e["load_s"])
        elif e.get("t") == "cell" and isinstance(e.get("wall_s"), (int, float)):
            out[str(e.get("arm"))] += float(e["wall_s"])
    return dict(out)


def arm_index(results: Path | None = None) -> dict[str, dict]:
    """``{gpuq job id: {"run", "arms": [{"name", "share", "key"}]}}`` from the A/B run directories' state.json / spec / events.

    ``share`` is the arm's part of the job's run time (measured seconds from the events; equal parts for a paired timing job), ``key`` names
    what the arm measured: tree, interpreter, model, settings and cells (a paired job: all its arms' trees), so two arms of different runs with
    one key measured the same thing twice."""
    root = (results or paths.RESULTS) / "ab"
    out: dict[str, dict] = {}
    for sf in root.glob("*/state.json"):
        try:
            st = json.loads(sf.read_text())
        except (OSError, ValueError):
            continue
        for name, rec in (st.get("jobs") or {}).items():
            if not isinstance(rec, dict) or not rec.get("job") or not rec.get("events"):
                continue
            try:
                spec = json.loads(
                    Path(
                        str(rec["events"]).replace(".events.jsonl", ".spec.json")
                    ).read_text()
                )
            except (OSError, ValueError):
                continue
            arms = [
                a
                for a in spec.get("arms") or []
                if isinstance(a, dict) and a.get("name")
            ]
            if not arms:
                continue
            model = str(spec.get("model") or st.get("model"))
            stem = name.split(".r")[0] if name.startswith("speed") else name
            # a paired timing job interleaves its arms: they share its seconds equally
            pair = name.startswith("speed.pairs")
            secs = {} if pair else _arm_seconds(Path(rec["events"]))
            tot = sum(secs.get(a["name"], 0.0) for a in arms)
            trees = tuple(str(a.get("tree")) for a in arms)
            rows = []
            for a in arms:
                share = (
                    1 / len(arms)
                    if pair or tot <= 0
                    else secs.get(a["name"], 0.0) / tot
                )
                key = (
                    (trees if pair else str(a.get("tree"))),
                    str(a.get("python")),
                    model,
                    json.dumps(a.get("env"), sort_keys=True),
                    json.dumps(a.get("proc_env"), sort_keys=True),
                    tuple(sorted(a.get("cells") or [])),
                    (
                        stem,
                        json.dumps(
                            [
                                spec.get("workloads"),
                                spec.get("shape"),
                                spec.get("tol_pct"),
                            ],
                            sort_keys=True,
                        ),
                    )
                    if pair
                    else "",
                )
                rows.append({"name": a["name"], "share": share, "key": key})
            # the driver does not trust the timing of a contended / paused job and reruns it: the minutes bought nothing
            out[str(rec["job"])] = {
                "run": st.get("run_id"),
                "arms": rows,
                "discard": bool(
                    rec.get("timing") and (rec.get("contended") or rec.get("paused"))
                ),
            }
    return out


AA_LABEL = re.compile(r"(^|-)aap?\d*(-|$)")
REFEQUIV_LABEL = re.compile(
    r"refequiv-(?P<model>.+)-(?P<base>[0-9a-f]{7})-(?P<cand>[0-9a-f]{7})(?P<cfg>-[0-9a-f]{6})?$"
)
# base arm + base control of a live refequiv: the part a cached base replaces
REFEQUIV_CONTROL = 2 / 3


def _refequiv_live_share(job: dict) -> float:
    """The part of a refequiv job's wall time spent in modes that measured their base live (a mode served from the base cache ran no base and
    no control): from the result file named by --out, else all of it."""
    cmd = [str(t) for t in job.get("cmd") or []]
    try:
        res = json.loads(Path(cmd[cmd.index("--out") + 1]).read_text())
        modes = [r for r in res if isinstance(r, dict) and r.get("wall_s")]
        total = sum(r["wall_s"] for r in modes)
        return (
            sum(r["wall_s"] for r in modes if r.get("base_cache") != "hit") / total
            if total
            else 1.0
        )
    except (ValueError, IndexError, OSError, TypeError):
        return 1.0


def _split(job: dict, idx: dict[str, dict], seen: dict) -> tuple[float, float, float]:
    """(useful, control, remeasure) minutes of a finished, successful job. ``control`` is the reference side the comparison needs;
    ``remeasure`` is a reference arm / paired job / refequiv base that an earlier successful job of ANOTHER run already measured
    (same tree, settings, model, cells: the reference cache or base reuse should have served it). ``seen`` carries the keys of the
    earlier successful jobs and is updated here."""
    run, _ = minutes(job)
    rec = idx.get(str(job.get("id")))
    if rec and rec.get("discard"):
        return 0.0, 0.0, 0.0  # counted as ``discarded`` by day_ledger
    if rec:
        useful = control = remeasure = 0.0
        new = []
        for a in rec["arms"]:
            m = run * a["share"]
            first = seen.get(a["key"])
            if first is not None and first != rec["run"]:
                remeasure += m
            elif a["name"].startswith(BASE_ARMS):
                control += m
            else:
                useful += m
            new.append(a["key"])
        for k in new:
            seen.setdefault(k, rec["run"])
        # an A/A repeats the same tree on purpose: it measures the noise floor
        if AA_LABEL.search(job.get("label", "")):
            control, remeasure = control + remeasure, 0.0
        return useful, control, remeasure
    m = REFEQUIV_LABEL.search(job.get("label", ""))
    if m and "refequiv" in job.get("label", ""):
        k = ("refequiv", m["model"], m["base"], m["cfg"])
        ctl = run * _refequiv_live_share(job) * REFEQUIV_CONTROL
        if k in seen:
            return run - ctl, 0.0, ctl
        seen[k] = job.get("id")
        return run - ctl, ctl, 0.0
    return run, 0.0, 0.0


FAIL_CLASSES = (
    "verdict",
    "infra",
    "timeout",
    "harness",
    "preempted",
    "superseded",
    "cancelled",
    "other",
)

# (class, regex over the log tail): the first hit wins. A job that ran to a verdict FAIL measured something; the rest burned GPU for nothing.
CLASS_RULES = (
    (
        "verdict",
        re.compile(
            r"trace: DIFFERENT|dispatch trace differs|RESULT FAIL|\bDIFFERS\b|!= solo|hit != cold|cand-base median|\bFAIL \(|\d+ failed, \d+ passed|session verdict: \d+ (?:FAIL|INCONCLUSIVE)"
        ),
    ),
    (
        "infra",
        re.compile(
            r"INFRA|ReadTimeout|RemoteProtocolError|not ready after|load failed|cannot be served|stream produced no token|out of memory|OOM|Insufficient Memory|kIOGPU|port \d+ is not free"
        ),
    ),
    (
        "harness",
        re.compile(
            r"refusing to submit|unrecognized arguments|the following arguments are required|unknown probe|FileNotFoundError|ModuleNotFoundError|No module named|cannot construct served length|empty capture|only \d+ of \d+ windows|only \d+ paired reps|NOT_RUN|usage:"
        ),
    ),
)


def classify(job: dict, log_dir: Path, superseded: bool = False) -> tuple[str, str]:
    """``(class, cause)`` of a job that did not succeed. Classes: verdict (ran to a FAIL answer), infra (server / transport / memory), timeout
    (declared timeout or no-output stall), harness (a precondition the tool could have checked before loading), preempted (stopped by gpuq
    for memory), superseded (a newer job of the same gate replaced it), cancelled (by hand), other."""
    state = job.get("state")
    if state == "cancelled":
        if job.get("cancel_reason") == "memory for p>=0 work":
            return "preempted", "stopped by gpuq for p>=0 memory (requeued)"
        if superseded or str(job.get("cancel_reason", "")).startswith("sibling"):
            return "superseded", "a newer job of the same gate replaced it"
        return "cancelled", "cancelled by hand"
    cause = _cause(log_dir, job)
    if state in ("timeout", "stalled", "lost"):
        return (
            "timeout",
            f"{state} after {minutes(job)[0]:.0f} min (declared {(job.get('timeout_s') or 0) / 60:.0f} min, stall {(job.get('stall_s') or 0) / 60:.0f} min)",
        )
    tail = ""
    with contextlib.suppress(OSError):
        text = (log_dir / f"{job['id']}.log").read_text(errors="replace")[-12000:]
        # the end of the log: earlier lines are progress and skips
        tail = "\n".join(
            [ln for ln in text.splitlines() if not ln.startswith("gpuq:")][-60:]
        )
    for klass, rx in CLASS_RULES:
        hit = next((ln for ln in reversed(tail.splitlines()) if rx.search(ln)), None)
        if hit:
            return klass, hit.strip()[:90]
    return "other", cause


def is_failure(job: dict) -> bool:
    state = job.get("state")
    return state in ("failed", "stalled", "timeout", "lost") or (
        state == "done" and job.get("rc") not in (0, None)
    )


LEDGER_COLS = (
    "useful",
    "control",
    "remeasure",
    "discarded",
    "verdict",
    "failed",
    "cancelled",
    "other",
)


def day_ledger(
    jobs: list[dict],
    idx: dict[str, dict] | None = None,
    seen: dict | None = None,
    log_dir: Path | None = None,
) -> dict[str, float]:
    """One day's GPU-min by purpose: ``useful`` (successful, new work), ``control`` (the reference side a comparison needs), ``remeasure``
    (a reference / paired job / refequiv base that an earlier job of another run had already measured: exact, from the run records),
    ``verdict`` (the job ran to a FAIL answer: it measured), ``failed`` (failed, stalled, timed out, lost: infra, timeout, harness),
    ``cancelled`` (preempted, superseded, by hand), ``other`` (still running). Jobs must come in start order so ``seen`` finds the first."""
    idx = idx if idx is not None else {}
    seen = seen if seen is not None else {}
    out = {"jobs": 0, **{k: 0.0 for k in LEDGER_COLS}}
    for j in jobs:
        run, _ = minutes(j)
        out["jobs"] += 1
        if j.get("state") == "done" and j.get("rc") in (0, None):
            u, c, r = _split(j, idx, seen)
            if (idx.get(str(j.get("id"))) or {}).get("discard"):
                out["discarded"] += run
            out["useful"] += u
            out["control"] += c
            out["remeasure"] += r
        elif is_failure(j):
            klass = classify(j, log_dir, False)[0] if log_dir else "other"
            out["verdict" if klass == "verdict" else "failed"] += run
        elif j.get("state") == "cancelled":
            out["cancelled"] += run
        else:
            out["other"] += run
    return out


def _days(gpuq_dir: Path, days: int) -> list[str]:
    names = {
        f.name[:4]
        for d in (gpuq_dir / "jobs", gpuq_dir / "jobs" / "archive")
        for f in d.glob("*-*.json")
    }
    return sorted(names)[-days:]


def window_jobs(gpuq_dir: Path, days: int) -> list[dict]:
    """The jobs of the last ``days`` days that have jobs, in start order."""
    jobs = [j for d in _days(gpuq_dir, days) for j in load_jobs(gpuq_dir, d)]
    return sorted(jobs, key=lambda j: j.get("started") or j.get("submitted") or 0.0)


def ledger(
    gpuq_dir: Path, days: int = 7, results: Path | None = None
) -> dict[str, dict[str, float]]:
    """The last ``days`` days that have jobs (job ids start with MMDD), oldest first, each as ``day_ledger``; "an earlier job already
    measured it" looks across the whole window, in start order."""
    idx = arm_index(results)
    seen: dict = {}
    by_day: dict[str, list[dict]] = defaultdict(list)
    for j in window_jobs(gpuq_dir, days):
        by_day[j["id"][:4]].append(j)
    return {
        d: day_ledger(by_day.get(d, []), idx, seen, gpuq_dir / "logs")
        for d in _days(gpuq_dir, days)
    }


def render_ledger(led: dict[str, dict[str, float]]) -> str:
    """The waste made visible: every day's GPU-min split by purpose, with the wasted share (re-measure + discarded + failed + cancelled).
    ``discarded`` is a timing job whose host was contended or paused (the driver reruns it); ``verdict`` (a job that ended in a FAIL answer) and ``control`` (the reference side) are measurements, not waste."""
    rows = [
        "| day | jobs | GPU-min | useful | control | re-measure | discarded | verdict FAIL | failed | cancelled | other | wasted |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    tot_all = dict.fromkeys(("jobs", *LEDGER_COLS), 0.0)
    for d, r in [*led.items(), ("total", None)]:
        if r is None:
            r = tot_all
        else:
            for k in tot_all:
                tot_all[k] += r[k]
        tot = sum(r[k] for k in LEDGER_COLS)
        waste = r["remeasure"] + r["discarded"] + r["failed"] + r["cancelled"]
        rows.append(
            f"| {d} | {r['jobs']:.0f} | {tot:.0f} | {r['useful']:.0f} | {r['control']:.0f} | {r['remeasure']:.0f} | {r['discarded']:.0f} | {r['verdict']:.0f} | "
            f"{r['failed']:.0f} | {r['cancelled']:.0f} | {r['other']:.0f} | {100 * waste / tot if tot else 0:.0f}% |"
        )
    return "\n".join(rows) + "\n"


def label_stem(label: str) -> str:
    """The label without digits / hashes, so runs of one gate group together."""
    return re.sub(r"[0-9a-f]{7,}|\d+", "N", label)[:48]


def causes(gpuq_dir: Path, days: int = 7, top: int = 10) -> list[dict]:
    """The top ``top`` reasons GPU minutes were lost in the window: failed, stalled, timed out and cancelled jobs, grouped by (class, cause,
    label stem), ranked by GPU minutes. A verdict FAIL is listed (it cost GPU) but flagged ``measured``."""
    jobs = window_jobs(gpuq_dir, days)
    last_sub: dict[tuple[str, str], float] = {}
    for j in jobs:
        key = (kind_of(j.get("label", "")), label_stem(j.get("label", "")))
        last_sub[key] = max(last_sub.get(key, 0.0), j.get("submitted") or 0.0)
    groups: dict[tuple[str, str, str], list[float]] = defaultdict(lambda: [0, 0.0])
    for j in jobs:
        if not (is_failure(j) or j.get("state") == "cancelled"):
            continue
        run, _ = minutes(j)
        key = (kind_of(j.get("label", "")), label_stem(j.get("label", "")))
        sup = j.get("state") == "cancelled" and last_sub[key] > (
            j.get("submitted") or 0.0
        )
        klass, cause = classify(j, gpuq_dir / "logs", sup)
        g = groups[(klass, re.sub(r"\d+", "N", cause)[:70], key[1])]
        g[0] += 1
        g[1] += run
    ranked = sorted(groups.items(), key=lambda kv: -kv[1][1])[:top]
    return [
        {
            "class": k[0],
            "cause": k[1],
            "stem": k[2],
            "jobs": v[0],
            "min": round(v[1], 1),
        }
        for k, v in ranked
    ]


def render_causes(rows: list[dict]) -> str:
    out = [
        "| # | GPU-min | jobs | class | cause | label stem |",
        "|---:|---:|---:|---|---|---|",
    ]
    for i, r in enumerate(rows, 1):
        out.append(
            f"| {i} | {r['min']:.0f} | {r['jobs']} | {r['class']} | {r['cause']} | {r['stem']} |"
        )
    return "\n".join(out) + "\n"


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
        help="per-day GPU-min by purpose (useful / control / re-measure / verdict FAIL / failed / cancelled) for the last DAYS days (default 7)",
    )
    ap.add_argument(
        "--causes",
        type=int,
        nargs="?",
        const=7,
        metavar="DAYS",
        help="top 10 causes of lost GPU-min over the last DAYS days (class, cause, label stem; default 7)",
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
    if a.causes:
        rows = causes(gq, a.causes)
        print(json.dumps(rows, indent=1) if a.json else render_causes(rows))
        return 0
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
