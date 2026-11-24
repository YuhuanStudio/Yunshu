"""The daily scoreboard: absolute speed numbers of the two tier-1 models on main, measured by the paired protocol of ``yunshu-verify ab``.

One A/A run per model (main against itself, resident servers, ABBA blocks, engine-side numbers, 4 residencies) at gpuq priority -1, so it only
uses the GPU when nothing else wants it. Cells: decode prose / code / zh, TTFT warm / cold / prefix at 1K / 8K / 32K / 128K, and decode with
8 simultaneous streams. The absolute number of a cell is the mean of the two arms' medians (the arms are one build); every row carries its pair
count, interval half-width and whether it meets the public bar (``publicdata.row_problems``), with the reasons when it does not: a long cell
runs 4-5 pairs by design (a 128K cold prefill is minutes), so it reads "below the bar" unless it reached 10 pairs.

    python -m yunshu_verify.daily plan                    # what would run and its GPU estimate; nothing is submitted
    python -m yunshu_verify.daily run [--day YYYYMMDD]    # submit the runs that have no verdict for the day yet (detached)
    python -m yunshu_verify.daily table --day YYYYMMDD    # write <results>/daily/<day>.md and .json from the verdicts
    python -m yunshu_verify.daily append --day YYYYMMDD --log docs/reports/PERF_TREND.md   # append the table once (never rewrites)
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

from . import REPO_ROOT, paths, publicdata

MODELS = {"27b": "qwen3.8-27b-oq4e-mtp", "fn": "qwen3.8-flash-next-oq2.5e-mtp"}
RUN = {
    "suite": "speed,conc",
    "ctx": "1024,8192,32768,131072",
    "conc_streams": "1,8",
    "priority": -1,
}  # one A/A run per model
# GPU minutes of one run: the A/A speed runs on record took 8-17 min (27B) and 21-35 min (Flash-Next) at 1K / 8K; the 32K / 128K cells add
# the long budget of ``pairedspeed.plan_long`` (about 90 min for both sizes at 4 blocks); the 8-stream conc stage took 13 min on 27B.
EST_GPU_MIN = {"27b": 125, "fn": 150}
CELL_ORDER = ("decode:prose", "decode:code", "decode:zh")


def label(day: str, key: str) -> str:
    return f"daily-{day}-{key}"


def argv(key: str, day: str, results: str | None = None) -> list[str]:
    cmd = [
        sys.executable, "-m", "yunshu_verify", "ab", "--base", "main", "--cand", "main", "--model", MODELS[key], "--suite", RUN["suite"],
        "--label", label(day, key), "--ctx", RUN["ctx"], "--conc-streams", RUN["conc_streams"], "--priority", str(RUN["priority"]), "--allow-underpowered", "--detach",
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


def pending(results: Path, day: str, key: str, now: float | None = None) -> bool:
    """True when the day's run of this model has neither a decided record nor one still moving (an INFRA_ERROR or an abandoned dir reruns)."""
    now = now or time.time()
    for d in (results / "ab").glob(f"{label(day, key)}-*"):
        v = d / "verdict.json"
        if v.exists():
            try:
                if json.loads(v.read_text()).get("overall") != "INFRA_ERROR":
                    return False
            except (OSError, ValueError):
                pass
        elif (
            d.is_dir()
            and now
            - max(
                (p.stat().st_mtime for p in d.rglob("*") if p.is_file()),
                default=d.stat().st_mtime,
            )
            < 6 * 3600
        ):
            return False
    return True


def run(results: Path, day: str, dry: bool = False) -> list[str]:
    out = []
    for key in MODELS:
        if not pending(results, day, key):
            out.append(f"{key}: already measured or running for {day}")
            continue
        cmd = argv(key, day, str(results) if results != paths.RESULTS else None)
        if dry:
            out.append(f"{key}: would run {' '.join(cmd[1:])}")
            continue
        r = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True)
        out.append(
            f"{key}: {'submitted' if r.returncode == 0 else 'FAILED rc ' + str(r.returncode)} {r.stdout.strip().splitlines()[-1:] or r.stderr[-200:]}"
        )
    return out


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
            + "\n".join(run(a.results, a.day, dry=True))
        )
        return 0
    if a.cmd == "run":
        print("\n".join(run(a.results, a.day)))
        return 0
    rs = rows(a.results, a.day)
    text = render(rs, a.day)
    if a.cmd == "table":
        out = a.results / "daily"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{a.day}.md").write_text(text)
        (out / f"{a.day}.json").write_text(
            json.dumps(
                [{k: v for k, v in r.items() if k != "fingerprint"} for r in rs],
                indent=1,
                default=str,
            )
        )
        print(text)
        return 0
    if not rs:
        print("nothing to append: no verdicts for this day", file=sys.stderr)
        return 1
    print("appended" if append(a.log, text, a.day) else "already in the log")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
