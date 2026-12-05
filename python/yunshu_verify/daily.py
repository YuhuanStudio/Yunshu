"""The daily scoreboard: absolute speed numbers of the two tier-1 models on main, measured by the paired protocol of ``yunshu-verify ab``.

One A/A run per model (main against itself, resident servers, ABBA blocks, engine-side numbers, 4 residencies) at gpuq priority -1, so it only
uses the GPU when nothing else wants it. Cells: decode prose / code / zh, TTFT warm / cold / prefix at 1K / 8K / 32K / 128K, and decode with
8 simultaneous streams. The absolute number of a cell is the mean of the two arms' medians (the arms are one build); every row carries its pair
count, interval half-width and whether it meets the public bar (``publicdata.row_problems``), with the reasons when it does not: a long cell
takes 10 pairs (``--long-pairs 10``: a 128K cold prefill is minutes, so a developer run stops at 4-5).

    python -m yunshu_verify.daily plan                    # what would run and its GPU estimate; nothing is submitted
    python -m yunshu_verify.daily run [--day YYYYMMDD]    # submit the runs that have no verdict for the day yet (detached)
    python -m yunshu_verify.daily table --day YYYYMMDD    # write <results>/daily/<day>.md and .json from the verdicts
    python -m yunshu_verify.daily append --day YYYYMMDD --log docs/reports/PERF_TREND.md   # append the table once (never rewrites)
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from . import REPO_ROOT, paths, publicdata

MODELS = {"27b": "qwen3.8-27b-oq4e-mtp", "fn": "qwen3.8-flash-next-oq2.5e-mtp"}
RUN: dict[str, Any] = {
    "suite": "speed,conc",
    "ctx": "1024,8192,32768,131072",
    "conc_streams": "1,8",
    "priority": -1,
    # the public bar's pair count on the 32K / 128K cells (a developer run takes 4-5)
    "long_pairs": 10,
}  # one A/A run per model
# GPU minutes of one run: the A/A speed runs on record took 8-17 min (27B) and 21-35 min (Flash-Next) at 1K / 8K; the 32K / 128K cells add
# the long cells at 10 pairs (``--long-pairs``): 27B cold prefill 1.5 ms/token, 10 x 2 arms x (131072 + 32768) tokens = about 82 min plus the cheap
# warm / prefix long cells and the loads; the 8-stream conc stage took 13 min on 27B.
EST_GPU_MIN = {"27b": 150, "fn": 180}
CELL_ORDER = ("decode:prose", "decode:code", "decode:zh")


def label(day: str, key: str) -> str:
    return f"daily-{day}-{key}"


def argv(key: str, day: str, results: str | None = None) -> list[str]:
    cmd: list[str] = [
        sys.executable, "-m", "yunshu_verify", "ab", "--base", "main", "--cand", "main", "--model", MODELS[key], "--suite", RUN["suite"],
        "--label", label(day, key), "--ctx", RUN["ctx"], "--conc-streams", RUN["conc_streams"], "--long-pairs", str(RUN["long_pairs"]), "--priority", str(RUN["priority"]), "--allow-underpowered", "--detach",
    ]  # fmt: skip
    return cmd + (["--results", results] if results else [])


def estimate(results: Path, key: str) -> tuple[float, str]:
    """GPU minutes of one run: the median of earlier ``daily-*`` runs of the model when there are 3, else the table above."""
    got = []
    for f in (results / "ab").glob(f"daily-*-{key}-*/verdict.json"):
        try:
            m = json.loads(f.read_text()).get("gpu_minutes")
        except (OSError, ValueError):
            continue
        if m:
            got.append(float(m))
    if len(got) >= 3:
        return statistics.median(got), f"median of {len(got)} earlier daily runs"
    return float(EST_GPU_MIN[key]), "estimate from the A/A runs on record"


# INFRA_ERROR / dead runs per model and day; a third try would only re-fail the same way until a person looks
MAX_ATTEMPTS = 2
# a run dir with no state.json yet (the child is still starting) counts as running for this long
FRESH_S = 600


def _alive(pid) -> bool:
    try:
        os.kill(int(pid or 0), 0)
    except PermissionError:
        return True  # another user's live process
    except (OSError, ValueError):
        return False
    return True


def run_state(d: Path, now: float) -> str:
    """One daily run dir: 'done' (a verdict, INFRA_ERROR aside), 'failed' (INFRA_ERROR), 'running' (its process is alive, or it started
    moments ago), 'dead' (no verdict and no process: a reboot or a crash; gpuq p-1 waits are in the process, so a long queue wait is 'running')."""
    v = d / "verdict.json"
    if v.exists():
        try:
            return (
                "failed"
                if json.loads(v.read_text()).get("overall") == "INFRA_ERROR"
                else "done"
            )
        except (OSError, ValueError):
            return "done"
    try:
        st = json.loads((d / "state.json").read_text())
    except (OSError, ValueError):
        st = None
    if st is not None:
        return "running" if _alive(st.get("pid")) else "dead"
    fresh = max(
        (p.stat().st_mtime for p in d.rglob("*") if p.is_file()),
        default=d.stat().st_mtime,
    )
    return "running" if now - fresh < FRESH_S else "dead"


def verdict_for(
    results: Path, day: str, key: str, now: float | None = None
) -> tuple[bool, str]:
    """(submit?, why). Never stacks: a model with ANY live daily run (a still-queued one from an earlier day included) or a decided run for the
    day is skipped; a dead or failed run is resubmitted up to MAX_ATTEMPTS times a day (the same commit resumes its own directory)."""
    now = now or time.time()
    states = {
        d: run_state(d, now)
        for d in sorted((results / "ab").glob(f"daily-*-{key}-*"))
        if d.is_dir()
    }
    live = [d.name for d, s in states.items() if s == "running"]
    if live:
        return False, f"already running ({live[0]})"
    today = [s for d, s in states.items() if d.name.startswith(label(day, key) + "-")]
    if "done" in today:
        return False, f"already measured for {day}"
    if len(today) >= MAX_ATTEMPTS:
        return False, f"{len(today)} failed or dead attempts for {day} (a person looks)"
    return True, "dead run resumes" if "dead" in today else "no run for the day"


def pending(results: Path, day: str, key: str, now: float | None = None) -> bool:
    return verdict_for(results, day, key, now)[0]


# the weekly upstream look: reference clones (refsync) and the vendored / patched / pinned check
UPSTREAM_EVERY_S = 7 * 86400
UPSTREAM_STEPS = (
    ("refsync", ["bash", str(REPO_ROOT / "scripts/dev/refsync.sh")]),
    ("vendor-check", [sys.executable, str(REPO_ROOT / "scripts/vendor/check_upstream.py")]),
)  # fmt: skip


def upstream_due(results: Path, now: float) -> bool:
    stamp = results / "daily" / "upstream.stamp"
    return not stamp.exists() or now - stamp.stat().st_mtime >= UPSTREAM_EVERY_S


def run_upstream(
    results: Path,
    day: str,
    dry: bool = False,
    now: float | None = None,
    timeout_s: int = 3600,
) -> list[str]:
    """Once a week: sync the reference clones, then run vendor-check; both outputs go to <results>/daily/upstream-<day>.md.
    CPU and network only (no GPU, no gpuq). vendor-check exits 1 when something upstream moved: that is the report, not a failure."""
    now = now or time.time()
    if not upstream_due(results, now):
        return ["upstream: checked within the last 7 days"]
    if dry:
        return ["upstream: would run " + ", ".join(n for n, _ in UPSTREAM_STEPS)]
    parts, out = [f"# Upstream check {day}\n"], []
    for name, cmd in UPSTREAM_STEPS:
        try:
            r = subprocess.run(
                cmd, cwd=REPO_ROOT, capture_output=True, text=True, timeout=timeout_s
            )
            rc, text = r.returncode, (r.stdout + r.stderr)[-200_000:]
        except subprocess.TimeoutExpired:
            rc, text = -1, f"timed out after {timeout_s} s"
        parts.append(f"## {name} (exit {rc})\n\n```\n{text}\n```\n")
        out.append(f"upstream {name}: exit {rc}")
    (results / "daily").mkdir(parents=True, exist_ok=True)
    (results / "daily" / f"upstream-{day}.md").write_text("\n".join(parts))
    (results / "daily" / "upstream.stamp").write_text(day)
    os.utime(results / "daily" / "upstream.stamp", (now, now))
    return out


def run(
    results: Path, day: str, dry: bool = False, upstream: bool = False
) -> list[str]:
    """Submit what is due. One flock across callers (a launchd tick and a person at once); the checks run under it.
    ``upstream`` also does the weekly upstream look (the launchd tick passes it; plain callers and tests do not)."""
    import fcntl

    (results / "daily").mkdir(parents=True, exist_ok=True)
    out = []
    with open(results / "daily" / ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for key in MODELS:
            ok, why = verdict_for(results, day, key)
            if not ok:
                out.append(f"{key}: skipped, {why}")
                continue
            cmd = argv(key, day, str(results) if results != paths.RESULTS else None)
            if dry:
                out.append(f"{key}: would run ({why}) {' '.join(cmd[1:])}")
                continue
            r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
            out.append(
                f"{key}: {'submitted' if r.returncode == 0 else 'FAILED rc ' + str(r.returncode)} {r.stdout.strip().splitlines()[-1:] or r.stderr[-200:]}"
            )
        if not dry:
            out += settle(results)
        if upstream:
            out += run_upstream(results, day, dry)
    return out


def settle(results: Path) -> list[str]:
    """Write <results>/daily/<day>.md and .json for every day whose runs are all decided and that has no table yet (the lead appends them to PERF_TREND.md)."""
    days: dict[str, list[str]] = {}
    for d in (results / "ab").glob("daily-*-*"):
        parts = d.name.split("-")
        if len(parts) >= 4 and parts[1].isdigit() and parts[2] in MODELS:
            days.setdefault(parts[1], []).append(run_state(d, time.time()))
    out = []
    for day, sts in sorted(days.items()):
        if (
            (results / "daily" / f"{day}.md").exists()
            or "running" in sts
            or "done" not in sts
        ):
            continue
        rs = rows(results, day)
        if rs:
            write_table(results, day, rs)
            out.append(f"table written: {results / 'daily' / (day + '.md')}")
    return out


def write_table(results: Path, day: str, rs: list[dict]) -> str:
    out = results / "daily"
    out.mkdir(parents=True, exist_ok=True)
    text = render(rs, day)
    (out / f"{day}.md").write_text(text)
    (out / f"{day}.json").write_text(
        json.dumps(
            [{k: v for k, v in r.items() if k != "fingerprint"} for r in rs],
            indent=1,
            default=str,
        )
    )
    return text


def _cell_key(metric: str) -> tuple:
    kind, _, rest = metric.partition("@")
    if metric in CELL_ORDER:
        return (0, CELL_ORDER.index(metric), 0)
    if metric.startswith("conc_decode"):
        return (2, metric, 0)
    size = {"1k": 1, "8k": 8, "32k": 32, "128k": 128}.get(rest.lower(), 0)
    return (
        1,
        size,
        ("ttft_warm", "ttft_cold", "ttft_prefix").index(kind)
        if kind in ("ttft_warm", "ttft_cold", "ttft_prefix")
        else 9,
    )


def rows(results: Path, day: str) -> list[dict]:
    from .store import ResultStore

    db = ResultStore(results).db
    cur = db.execute(
        "SELECT r.run_id, r.model, r.cand, r.cand_dirty, r.overall, r.started, e.fingerprint, e.source, m.metric, m.protocol, m.unit, "
        "m.base_median, m.cand_median, m.mde_pct, m.n, m.verdict FROM ab_metrics m JOIN ab_runs r USING (run_id) LEFT JOIN env e USING (run_id) "
        "WHERE r.label LIKE ? ORDER BY r.model, r.started",
        (f"daily-{day}-%",),
    )
    cols = [c[0] for c in cur.description]
    out = []
    for raw in cur.fetchall():
        r = dict(zip(cols, raw, strict=True))
        fp = json.loads(r["fingerprint"]) if r["fingerprint"] else None
        vals = [v for v in (r["base_median"], r["cand_median"]) if v is not None]
        r["absolute"] = statistics.mean(vals) if vals else None
        r["mde_pct"] = r["mde_pct"]
        r["problems"] = publicdata.row_problems(
            {**r, "mde_pct": r["mde_pct"]}, fp, r["source"]
        )
        r["env"] = {
            k: fp[k]
            for k in (
                "macos",
                "chip",
                "mem_gb",
                "power",
                "thermal",
                "load1",
                *publicdata.PINS,
            )
            if fp and k in fp
        }
        out.append(r)
    out.sort(key=lambda r: (r["model"], _cell_key(r["metric"])))
    return out


def render(rs: list[dict], day: str) -> str:
    lines = [
        f"## {day[:4]}-{day[4:6]}-{day[6:]} Daily scoreboard (main, A/A paired, engine-side numbers)",
        "",
    ]
    if not rs:
        return "\n".join(lines + ["No verdicts for this day yet.", ""])
    commits = sorted({str(r["cand"])[:9] for r in rs})
    env = rs[0]["env"]
    lines += [
        f"Commit {', '.join(commits)}; "
        + ", ".join(
            f"{k} {env[k]}"
            for k in (
                "chip",
                "mem_gb",
                "macos",
                "power",
                "thermal",
                "load1",
                *publicdata.PINS,
            )
            if k in env
        )
        + ".",
        "Absolute = mean of the two arms' medians (one build on both). Bar = the public bar (10+ pairs, MDE <= 3 %, live clean environment, pinned MLX): "
        "a row that misses it is a diagnostic number, with the reason.",
        "",
        "| Model | Cell | Absolute | Pairs | MDE % | Verdict | Public bar |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rs:
        a = r["absolute"]
        mde = "-" if r["mde_pct"] is None else f"{r['mde_pct']:.1f}"
        bar = "yes" if not r["problems"] else "no: " + "; ".join(r["problems"])
        lines.append(
            f"| {r['model']} | {r['metric']} | {'-' if a is None else f'{a:.4g}'} {r['unit'] or ''} | {r['n'] or 0} | {mde} | {r['verdict']} | {bar} |"
        )
    return "\n".join(lines) + "\n"


def append(log: Path, text: str, day: str) -> bool:
    """Append the day's section once (a heading with the date already in the log is left alone); never rewrites older text."""
    head = text.splitlines()[0]
    body = log.read_text() if log.exists() else ""
    if head in body:
        return False
    with open(log, "a", encoding="utf-8") as f:
        f.write(("\n" if body and not body.endswith("\n\n") else "") + text)
    return True


def main(argv_: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan", "run", "table", "append"))
    ap.add_argument("--day", default=time.strftime("%Y%m%d"))
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument(
        "--log", type=Path, default=REPO_ROOT / "docs/reports/PERF_TREND.md"
    )
    a = ap.parse_args(argv_)
    if a.cmd == "plan":
        total = 0.0
        for key in MODELS:
            m, why = estimate(a.results, key)
            total += m
            print(
                f"{key}: {MODELS[key]} about {m:.0f} GPU min ({why}); priority {RUN['priority']}, runs only when the GPU is otherwise idle"
            )
        print(
            f"total about {total / 60:.1f} GPU h per day\n"
            + "\n".join(run(a.results, a.day, dry=True, upstream=True))
        )
        return 0
    if a.cmd == "run":
        print("\n".join(run(a.results, a.day, upstream=True)))
        return 0
    rs = rows(a.results, a.day)
    text = render(rs, a.day)
    if a.cmd == "table":
        print(write_table(a.results, a.day, rs))
        return 0
    if not rs:
        print("nothing to append: no verdicts for this day", file=sys.stderr)
        return 1
    print("appended" if append(a.log, text, a.day) else "already in the log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
