"""Read-only views of the GPU queue: wait, status, stats and the result summaries."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from gpuq_contention import contention_config, requires_quiet
from gpuq_jobs import FINAL, SHORT_MIN, _archived, _jobs, _lane_short, _run_s
from gpuq_policy import (
    SHORT_SHARE,
    _eff_priority,
    _waiting_top,
    interleave_budget,
    unknown_first,
)
from gpuq_process import _draining, job_alive
from gpuq_serving import load_serving_config
from gpuq_state import (
    POLL_S,
    _daemon_running,
    _read,
    clock,
    hold_state,
    job_path,
    paths,
)

_NOISE = ("gpuq:", "[transformers]", "Traceback", "  File ")


def result_summary(log: Path, lines: int = 3) -> str:
    """The job's last meaningful output lines, stored in its record at the end so its result survives without a reader.

    Workers die on usage limits and the lead's watchdog was once silenced by marking ~11,850 jobs read unread
    (2026-10-25); `watchdog.py backlog` and `gpuq status` show this summary for every finished job nobody has read."""
    try:
        tail = log.read_bytes()[-8000:].decode("utf-8", "replace").splitlines()
    except OSError:
        return ""
    keep = [
        t.strip()
        for t in tail
        if t.strip() and not t.startswith(_NOISE) and " INFO " not in t
    ]
    error = real_error_line(tail)
    body = [x for x in keep[-lines:] if x != error]
    return " | ".join(x[:160] for x in ([error] if error else []) + body)[:480]


def real_error_line(lines: list[str]) -> str:
    """The line that says what failed: the exception line closing the last Traceback, else the
    first FATAL / Error: line. Trailing shell noise (`Killed: 9`) is never this line."""
    last_tb = None
    for i, t in enumerate(lines):
        if t.startswith("Traceback (most recent call last)"):
            for u in lines[i + 1 :]:
                if u.strip() and not u[:1].isspace():
                    last_tb = u.strip()
                    break
    if last_tb:
        return last_tb[:160]
    for t in lines:
        if t.startswith("FATAL") or "Error:" in t:
            return t.strip()[:160]
    return ""


def _output_issues(job: dict) -> list[str]:
    # Keep standalone execution and importlib-based tests on the same validator.
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gpuq_digest import output_issues  # noqa: PLC0415

    return output_issues(job)


def requeue_note(j: dict) -> str:
    """A job that was stopped to make room (memory for p>=0 work) and queued again under a new id: loud, because waiting on the old id
    would otherwise read as a failure and the work continues elsewhere."""
    if not j.get("requeued_as"):
        return ""
    why = j.get("cancel_reason") or "requeued"
    return f"REQUEUED as {j['requeued_as']} ({why}): wait on {j['requeued_as']}"


def wait(ids: list[str], max_seconds: float | None = None, tend=None) -> int:
    """Until every job has ended. ``tend`` keeps the queue served meanwhile (it starts a daemon when there is none)."""
    deadline = None if max_seconds is None else time.monotonic() + max_seconds
    warned = False
    while True:
        jobs = [(jid, _read(job_path(jid))) for jid in ids]
        if (
            not warned
            and any(
                j and j.get("state") == "pending" and j.get("device") == "m3"
                for _, j in jobs
            )
            and (closed := quarantine_line())
        ):
            print(f"gpuq: {closed}", file=sys.stderr, flush=True)
            warned = True
        pending = any(j and j.get("state") not in FINAL for _, j in jobs)
        if not pending or (deadline is not None and time.monotonic() >= deadline):
            break
        if tend is not None:
            tend()
        delay = POLL_S * 2
        if deadline is not None:
            delay = min(delay, max(0.0, deadline - time.monotonic()))
        time.sleep(delay)
    bad = False
    contended = False
    for jid, j in jobs:
        issues = _output_issues(j) if j else ["job not found"]
        state = j.get("state", "missing")
        print(
            f"{jid}: {display_state(j) if j else state} rc={j.get('rc')} device={j.get('device', 'm5')} missing_outputs={json.dumps(issues)} "
            f"log={paths.logs / (jid + '.log')}"
        )
        contended = contended or (bool(j.get("contended")) and requires_quiet(j))
        bad = (
            bad
            or not j
            or (
                state in FINAL and (state != "done" or j.get("rc") != 0 or bool(issues))
            )
        )
    for jid, j in jobs:
        if j and (note := requeue_note(j)):
            print(f"gpuq: {jid} {note}", file=sys.stderr)
            print(f"{jid}: {note}")
    if pending:
        unfinished = [jid for jid, j in jobs if j and j.get("state") not in FINAL]
        print(
            f"gpuq: --max-seconds elapsed with {len(unfinished)} job(s) unfinished: {' '.join(unfinished)}",
            file=sys.stderr,
        )
    # An unfinished job takes precedence: callers must keep waiting even if a peer failed.
    return 2 if pending else (1 if bad else (3 if contended else 0))


def display_state(j: dict) -> str:
    """State column: running jobs may be 'paused'; pending ones 'wait-idle' / 'wait-mem'."""
    if j["state"] == "running" and j.get("paused"):
        return "paused"
    if j["state"] == "pending" and j.get("waiting"):
        return f"wait-{j['waiting']}"
    if j["state"] == "done" and j.get("contended"):
        return "contended"
    return j["state"]


def stats(hours: float = 24.0) -> None:
    """GPU use per line over the last ``hours``: active minutes, how many jobs ended
    without a usable result (failed / timeout / stalled / lost / contended timing)
    and the minutes they burned. The number to drive down."""
    now = clock.now()
    lines: dict[str, list[float]] = {}
    for j in _jobs() + _archived():
        st, en = j.get("started"), j.get("ended")
        if not st or not en or now - en > hours * 3600:
            continue
        paused = sum((b or en) - a for a, b in j.get("pauses") or [])
        mins = max(0.0, en - st - paused) / 60
        bad = j["state"] in ("failed", "timeout", "stalled", "lost") or bool(
            j["state"] == "done" and j.get("contended") and requires_quiet(j)
        )
        row = lines.setdefault((j.get("label") or "?").split("-")[0], [0, 0, 0.0, 0.0])
        row[0] += 1
        row[1] += bad
        row[2] += mins
        row[3] += mins if bad else 0.0
    total = [sum(r[i] for r in lines.values()) for i in range(4)]
    inter = sum(
        _run_s(j, now, now - hours * 3600)
        for j in (_jobs() + _archived())
        if j.get("interleaved")
    )
    print(f"short-lane interleaved: {inter / 60:.1f} min")
    print(
        f"last {hours:g} h: {total[0]:.0f} jobs, {total[2]:.0f} GPU min, "
        f"{total[3]:.0f} min wasted ({100 * total[3] / max(total[2], 1):.1f}%)"
    )
    for name, (n, b, m, w) in sorted(lines.items(), key=lambda kv: -kv[1][3]):
        print(
            f"  {name:14} jobs={n:3.0f} bad={b:3.0f} gpu={m:6.1f} min wasted={w:6.1f} min"
        )


def job_line(j: dict) -> str:
    """Who submitted a job: its YV_LINE (branch), else GPUQ_OWNER, else the cwd's directory name."""
    env = j.get("env") if isinstance(j.get("env"), dict) else {}
    return (
        env.get("YV_LINE")
        or env.get("GPUQ_OWNER")
        or Path(j.get("cwd") or "?").name
        or "?"
    )


def line_depth(jobs: list[dict], now: float) -> list[tuple[str, int, int, float]]:
    """(line, pending, running, estimated minutes) per submitting line over the pending and running jobs, biggest first.
    The estimate is the declared timeout (an upper bound); a running job counts what is left of it."""
    acc: dict[str, list] = {}
    for j in jobs:
        if j.get("state") not in ("pending", "running") or j.get("cancel"):
            continue
        t = float(j.get("timeout_s") or 0)
        if j["state"] == "running":
            t = max(0.0, t - (now - float(j.get("started") or now)))
        row = acc.setdefault(job_line(j), [0, 0, 0.0])
        row[0 if j["state"] == "pending" else 1] += 1
        row[2] += t / 60
    return sorted(((k, v[0], v[1], v[2]) for k, v in acc.items()), key=lambda r: -r[3])


TIMEOUT_WARN_FACTOR = float(os.environ.get("GPUQ_TIMEOUT_WARN_FACTOR", 4))
TIMEOUT_WARN_MIN_N = int(os.environ.get("GPUQ_TIMEOUT_WARN_MIN_N", 3))
TIMEOUT_WARN_MIN_S = float(os.environ.get("GPUQ_TIMEOUT_WARN_MIN_S", 1200))


def timeout_warnings(jobs: list[dict], limit: int = 5) -> list[str]:
    """Pending / running jobs whose declared timeout is far above what jobs with the same label (sha and stamp tokens dropped) really
    ran: more than TIMEOUT_WARN_FACTOR x the slowest of >= TIMEOUT_WARN_MIN_N successful runs, and over TIMEOUT_WARN_MIN_S. An inflated timeout
    inflates the queue estimate and the memory / drain accounting, so it is shown, never changed."""
    from gpuq_policy import _label_key

    hist: dict[str, list[float]] = {}
    for j in jobs:
        if (
            j.get("state") == "done"
            and j.get("rc") == 0
            and j.get("started")
            and j.get("ended")
        ):
            hist.setdefault(_label_key(j.get("label", "")), []).append(
                float(j["ended"]) - float(j["started"])
            )
    out = []
    for j in jobs:
        if j.get("state") not in ("pending", "running") or j.get("cancel"):
            continue
        h = hist.get(_label_key(j.get("label", "")), [])
        t = float(j.get("timeout_s") or 0)
        if (
            len(h) >= TIMEOUT_WARN_MIN_N
            and t >= TIMEOUT_WARN_MIN_S
            and t > TIMEOUT_WARN_FACTOR * max(h)
        ):
            out.append(
                f"timeout warning: {j['id']} declares {t / 60:.0f} min, {len(h)} earlier runs of this label took at most {max(h) / 60:.0f} min "
                f"(median {sorted(h)[len(h) // 2] / 60:.0f}); the queue estimate counts the declared value"
            )
    return out[:limit]


def restart_blockers(jobs: list[dict], alive, daemon_up: bool = False) -> list[dict]:
    """Running jobs a daemon restart must wait for: local (non-m3) jobs whose own process lives (``alive(job)``). A
    paused one is skipped, the next daemon continues it; but not one without ``pid_start`` (old version), which that daemon could
    never continue: it would be lost at once, with its process stopped in memory.
    Under a running daemon a job without a pid is being started this moment: a restart now would leave a record nobody can follow.
    Remote m3 jobs are never waited for (see remote_running): a drain could not end them sooner."""
    return [
        j
        for j in jobs
        if j["state"] == "running"
        and j.get("device", "m5") != "m3"
        and not (j.get("paused") and j.get("pid_start") is not None)
        and (alive(j) if j.get("pid") else daemon_up)
    ]


def remote_running(jobs: list[dict]) -> list[dict]:
    """Jobs on the laptop lane whose worker thread lives in the daemon: a restart would stop and mark them lost."""
    return [j for j in jobs if j["state"] == "running" and j.get("device") == "m3"]


def drain_line(jobs: list[dict], now: float) -> str:
    try:
        since = float((paths.root / "drain").read_text().split()[1])
    except (OSError, ValueError, IndexError):
        since = now
    waited = max(0.0, now - since)
    blockers = restart_blockers(jobs, job_alive, _daemon_running())
    head = f"draining for {waited / 60:.1f} min: nothing new starts"
    if not blockers:
        return head + "; no local job is running, the restart is about to proceed"
    parts = [
        f"{j['id']} ({j.get('label') or '-'}, running {max(0.0, now - (j.get('started') or now)) / 60:.1f} min)"
        for j in blockers
    ]
    return head + "; the restart waits for " + ", ".join(parts)


def hold_line(jobs: list[dict], now: float) -> str:
    """The operator's hold in one line, with what still runs; '' without one."""
    held = hold_state(now)
    if not held:
        return ""
    running = [j["id"] for j in jobs if j["state"] == "running" and not j.get("paused")]
    until = time.strftime("%m-%d %H:%M", time.localtime(held["until"]))
    left = (held["until"] - now) / 60
    why = f" ({held['reason']})" if held.get("reason") else ""
    line = f"HOLD until {until}, {left:.0f} min left{why}: nothing new starts; `gpuq release` ends it"
    return line + (f"; still running: {', '.join(running)}" if running else "")


def quarantine_line() -> str:
    """The laptop lane is closed until somebody deletes the file; '' when it is open."""
    path = paths.root / "m3-quarantine.json"
    if not path.exists():
        return ""
    q = _read(path)
    return (
        f"m3: QUARANTINED since job {q.get('job')} ({q.get('error')}): no laptop job starts; check that nothing of it runs there, "
        f"then delete {path}"
    )


def prio_note(j: dict, now: float, wt: int) -> str:
    """'(eff pN)' on a pending job whose effective priority differs from the declared one (a lead cap)."""
    if j.get("state") != "pending":
        return ""
    e = _eff_priority(j, now, wt)
    return f"(eff p{e})" if e != j.get("priority", 0) else ""


def status() -> None:
    now = clock.now()
    rows = _jobs()
    active = [j for j in rows if j["state"] in ("pending", "running")]
    recent = [
        j for j in rows if j["state"] in FINAL and now - j.get("ended", 0) < 6 * 3600
    ]
    daemon_up = _daemon_running()
    print(f"daemon: {'up' if daemon_up else 'down'}")
    if not daemon_up:
        print("daemon is down: run `gpuq restart` (or submit a job) to start it")
    if _draining():
        print(drain_line(rows, now))
    if held := hold_line(rows, now):
        print(held)
    if closed := quarantine_line():
        print(closed)
    if unknown := unknown_first(load_serving_config()):
        print(f"WINDOW_FIRST names no job of this queue: {', '.join(unknown)}")
    idle = (
        _read(paths.root / "m3-idle.json")
        if (paths.root / "m3-idle.json").exists()
        else {}
    )
    if (
        idle
        and not idle.get("dispatch")
        and any(j.get("device") == "m3" for j in active)
    ):
        print(
            f"m3: waiting for the laptop to be idle {idle.get('need_s', 0):.0f}s "
            f"(idle {idle.get('idle_s')}s at the last probe)"
        )
    cfg = load_serving_config()
    if cfg.get("urls"):
        print(f"serving gate: {', '.join(cfg['urls'])}")
    pending = [j for j in active if j["state"] == "pending"]
    running = [j for j in active if j["state"] == "running"]
    if pending and not any(not j.get("paused") for j in running):
        reasons = []
        if not daemon_up:
            reasons.append("daemon down")
        if any(j.get("paused") for j in running):
            reasons.append(
                "pause: "
                + ", ".join(
                    f"{j['id']} ({j.get('pause_reason') or 'serving'})" for j in running
                )
            )
        for j in pending:
            why = j.get("waiting")
            explanation = {
                "mem": "memory admission (free memory minus job need is below reserve, or unknown during preemption)",
                "idle": "serving (busy or idle-start window)",
                "server": "the server that grants memory and GPU time does not answer (serving.json: ledger)",
                "pause": "pause",
                "cpu": "CPU contention (waiting for continuous quiet window)",
            }.get(why)
            if explanation:
                reasons.append(f"{j['id']}: {explanation}")
        print(
            "idle: "
            + "; ".join(reasons or ["awaiting daemon scheduling/admission poll"])
        )
    used, long_, allowed = interleave_budget(rows, now)
    shorts = [j["id"] for j in pending if _lane_short(j)]
    print(
        f"short lane (<= {SHORT_MIN:g} min): interleave budget {used / 60:.1f}/{allowed / 60:.1f} min "
        f"({SHORT_SHARE:.0%} of {long_ / 60:.0f} long min in 2 h); pending short: {len(shorts)}"
    )
    depth = line_depth(rows, now)
    if depth:
        print(
            "queue by line (pending+running, est = declared timeout): "
            + "; ".join(f"{k} {p + r} jobs ~{m:.0f} min" for k, p, r, m in depth)
        )
    for w in timeout_warnings(rows + _archived()):
        print(w)
    wt = _waiting_top(pending)
    for j in active + recent[-15:]:
        t0 = j.get("started", j["submitted"])
        age = (j.get("ended") or now) - t0
        np = len(j.get("pauses", []))
        extra = f"  pauses={np}" if np else ""
        if note := requeue_note(j):
            extra += f"  {note}"
        if j.get("peak_gb"):
            extra += f"  peak={j['peak_gb']:g}G/{float(j.get('mem_gb') or 0):g}G"
        if j.get("overrun_gb"):
            extra += f"  OVERRUN peak {j['overrun_gb']:g}G > declared {float(j.get('mem_requested_gb') or j.get('mem_gb') or 0):g}G"
        if j.get("overrun_flag") and j["state"] == "running":
            extra += f"  !! {j['overrun_flag']}"
        if requires_quiet(j):
            start = j.get("quiet_hold_started")
            held = (
                max(0.0, now - start)
                if start is not None
                else j.get("quiet_hold_elapsed_s", 0)
            )
            limit = j.get(
                "quiet_hold_limit_s",
                min(
                    contention_config(j)["max_wait_s"],
                    float(os.environ.get("GPUQ_QUIET_HOLD_MAX_S", 300)),
                ),
            )
            reason = (
                j.get("quiet_hold_reason")
                if start is not None or j["state"] != "pending"
                else j.get("waiting") or "GPU priority/fairness"
            )
            extra += f"  held={held:.0f}/{limit:g}s ({reason})"
            if j.get("quiet_deferrals"):
                extra += f"  deferred {j['quiet_deferrals']}x for: {j.get('quiet_defer_reason')}"
        if _lane_short(j):
            extra += "  short" + (" interleaved" if j.get("interleaved") else "")
        print(
            f"{display_state(j):>9}  device={j.get('device', 'm5')}  {age:6.0f}s  p{j.get('priority', 0)}{prio_note(j, now, wt)}  {j['id']}{extra}"
        )
