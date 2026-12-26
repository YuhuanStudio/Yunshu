"""Append measured A/B speed / concurrency verdicts to docs/reports/PERF_TREND.md (MS-151): one compact entry per run, once.

    python -m yunshu_verify.perf_trend_log plan   [--since YYYYMMDD] [--label SUBSTR] [--merged]   # which entries would be appended
    python -m yunshu_verify.perf_trend_log append [--since YYYYMMDD] [--label SUBSTR] [--merged]   # append them (never rewrites older text)

PERF_TREND.md is a benchmark log, so only a real measurement qualifies: base and candidate differ (an A/A noise run is not a trend entry), the
run's overall is PASS or FAIL, and at least one speed / concurrency stage is PASS or FAIL with measured cells (base and cand numbers) and no
harness-failure reason (a generation that stopped early, missing cells, no speculation counters, a drifting arm, no comparable metrics).
INFRA, NOT_RUN, INCONCLUSIVE and underpowered stages never appear. The entry is a table of those cells (base, cand, delta, noise or CI) plus
the verdict and run id, and carries ``<!-- yv-run: RUN_ID -->`` so a log that already has the run is left alone and a timer can run it. The
daily scoreboard has its own appender (``yunshu_verify.daily append``)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from . import REPO_ROOT, paths
from .copied import display

DECIDED = ("PASS", "FAIL")
PERF_STAGES = ("speed", "speed_long", "speed_ttft_long", "gspec_speed", "conc")
MEASURED = (
    "ok",
    "neutral",
    "improvement",
    "regression",
)  # a cell verdict with numbers behind it (not inconclusive / drift)
HARNESS_FAILURE = re.compile(
    r"stopped after|too few tokens|no decode rate|missing |no speculation counters|no comparable|DRIFT|claims a prefix cache|infra|not run|could not|error",
    re.I,
)


_run_mark = re.compile(r"<!-- yv-run: (\S+) -->")


def _key(side) -> str:
    return str(side.get("key") if isinstance(side, dict) else side)


def _num(x) -> str:
    return f"{x:.4g}" if isinstance(x, (int, float)) else "?"


def _cells(stage: dict) -> list[dict]:
    n = stage.get("numbers") or {}
    out = []
    for c in (n.get("cells") or []) + (n.get("pairs") or []):
        if (
            c.get("verdict") in MEASURED
            and isinstance(c.get("base_median"), (int, float))
            and isinstance(c.get("cand_median"), (int, float))
            and isinstance(c.get("delta_pct"), (int, float))
        ):
            out.append(c)
    return out


def measured_stages(v: dict) -> list[tuple[dict, list[dict]]]:
    """(stage, measured cells) for each speed / concurrency stage decided PASS / FAIL with numbers and no harness-failure reason."""
    out = []
    for s in v.get("stages") or []:
        if s.get("name") not in PERF_STAGES or s.get("status") not in DECIDED:
            continue
        if any(HARNESS_FAILURE.search(str(r)) for r in s.get("reasons") or []):
            continue
        cells = _cells(s)
        if cells:
            out.append((s, cells))
    return out


def _noise(c: dict) -> str:
    if "noise_pct" in c:
        return f"noise {_num(c['noise_pct'])}%, n={c.get('n', '?')}"
    ci = c.get("ci_pct")
    ci_s = (
        f"CI [{_num(ci[0])}, {_num(ci[1])}]%, "
        if isinstance(ci, list) and len(ci) == 2
        else ""
    )
    return f"{ci_s}{c.get('n_pairs', '?')} pairs"


def is_merged(commit: str, repo: Path, ref: str = "main") -> bool:
    """True when ``commit`` is an ancestor of ``ref`` (the verdict's candidate landed)."""
    if not commit:
        return False
    return (
        subprocess.run(
            ["git", "-C", str(repo), "merge-base", "--is-ancestor", commit, ref],
            capture_output=True,
        ).returncode
        == 0
    )


def merge_commit(commit: str, repo: Path, ref: str = "main") -> str:
    """The commit on ``ref`` that brought ``commit`` in: the first merge on the ancestry path, else ``commit`` itself (it is on main)."""
    r = subprocess.run(
        [
            "git",
            "-C",
            str(repo),
            "rev-list",
            "--ancestry-path",
            "--merges",
            "--reverse",
            f"{commit}..{ref}",
        ],
        capture_output=True,
        text=True,
    )
    first = r.stdout.split()[:1]
    return first[0] if first else commit


def entry(v: dict, merged: str = "") -> str:
    """The compact PERF_TREND entry of a run, or "" when no speed / concurrency stage has a real measured verdict."""
    stages = measured_stages(v)
    if not stages:
        return ""
    day = time.strftime("%Y-%m-%d", time.localtime(v.get("ended") or 0))
    base, cand = v.get("base") or {}, v.get("cand") or {}
    short = lambda c: str(c.get("commit") or c.get("key") or "?")[:9]  # noqa: E731
    commits = f"base {short(base)} -> cand {short(cand)}" + (
        f", merged as {merged[:9]}" if merged else ""
    )
    verdict = ", ".join(f"{s['name']} {s['status']}" for s, _ in stages)
    lines = [
        f"## {day} - {v.get('model', '?')}: {v['label']} ({verdict})",
        "",
        f"yv `{v['run_id']}` (run overall {v['overall']}): {commits}, suite {v.get('suite', '?')}"
        + (f", {v['rounds']} rounds." if v.get("rounds") else "."),
        "",
        "| stage | cell | base | cand | delta | noise / CI | copied | cell verdict |",
        "|---|---|---|---|---|---|---|---|",
    ]
    quiet = []
    for s, cells in stages:
        shown = [c for c in cells if c["verdict"] in ("regression", "improvement")]
        rest = [c for c in cells if c not in shown]
        if (
            not shown
        ):  # a flat run still shows its largest moves, so the log has numbers to read
            shown = sorted(rest, key=lambda c: -abs(c["delta_pct"]))[:3]
            rest = [c for c in rest if c not in shown]
        for c in shown:
            lines.append(
                f"| {s['name']} | {c.get('metric', '?')} | {_num(c['base_median'])} | {_num(c['cand_median'])} | "
                f"{c['delta_pct']:+.1f}% | {_noise(c)} | {display(c)} | {c['verdict']} |"
            )
        if rest:
            top = max(rest, key=lambda c: abs(c["delta_pct"]))
            quiet.append(
                f"{s['name']}: {len(rest)} more cells not flagged (largest |delta| {abs(top['delta_pct']):.1f}% in {top.get('metric', '?')}, "
                f"its {_noise(top)})"
            )
    if quiet:
        lines += ["", "; ".join(quiet) + "."]
    return "\n".join(lines) + f"\n\n<!-- yv-run: {v['run_id']} -->\n"


def candidates(
    results: Path,
    since: str = "",
    label: str = "",
    merged_into: Path | None = None,
) -> list[tuple[dict, str]]:
    """(verdict, entry text) for every qualifying run under <results>/ab, oldest first. With ``merged_into`` (a repo), only runs whose
    candidate commit is already on that repo's main (one entry per merged verdict, nothing for a branch that never landed)."""
    out = []
    # a verdict file is written when its run ends: one last modified before the first wanted day cannot qualify
    floor = time.mktime(time.strptime(since, "%Y%m%d")) if since else 0.0
    for vf in sorted((results / "ab").glob("*/verdict.json")):
        try:
            if floor and vf.stat().st_mtime < floor:
                continue
            v = json.loads(vf.read_text())
        except (OSError, ValueError):
            continue
        if v.get("overall") not in DECIDED or _key(v.get("base")) == _key(
            v.get("cand")
        ):
            continue
        if label and label not in str(v.get("label", "")):
            continue
        day = time.strftime("%Y%m%d", time.localtime(v.get("ended") or 0))
        if since and day < since:
            continue
        commit = str((v.get("cand") or {}).get("commit") or "")
        if merged_into is not None and not is_merged(commit, merged_into):
            continue
        text = entry(
            v, merge_commit(commit, merged_into) if merged_into is not None else ""
        )
        if text:
            out.append((v, text))
    out.sort(key=lambda t: t[0].get("ended") or 0)
    return out


def append(log: Path, entries: list[tuple[dict, str]]) -> list[str]:
    """Append the entries whose run id is not in the log yet; returns the run ids written."""
    body = log.read_text() if log.exists() else ""
    have = set(_run_mark.findall(body))
    tail = body[-2:]
    written = []
    with open(log, "a", encoding="utf-8") as f:
        for v, text in entries:
            if v["run_id"] in have:
                continue
            sep = "\n" if tail and tail != "\n\n" else ""
            f.write(sep + text)
            tail = (tail + sep + text)[-2:]
            have.add(v["run_id"])
            written.append(v["run_id"])
    return written


def sync(
    repo: Path = REPO_ROOT, results: Path | None = None, since: str | None = None
) -> list[str]:
    """What the nightly housekeeping runs on the main checkout: append every merged decided perf verdict of the last 14 days
    that is not yet in docs/reports/PERF_TREND.md (the file is left modified in the working tree for the next commit)."""
    if since is None:
        since = time.strftime(
            "%Y%m%d", time.localtime(time.time() - 14 * 86400)
        )  # never further back: the first nightly must not append the whole store
    log = repo / "docs/reports/PERF_TREND.md"
    if not log.exists():
        return []
    return append(
        log, candidates(results or paths.RESULTS, since, "", merged_into=repo)
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan", "append"))
    ap.add_argument(
        "--since",
        default="",
        help="YYYYMMDD: only runs that ended on or after this day",
    )
    ap.add_argument("--label", default="")
    ap.add_argument(
        "--merged",
        action="store_true",
        help="only runs whose candidate commit is already on this repo's main",
    )
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument(
        "--log", type=Path, default=REPO_ROOT / "docs/reports/PERF_TREND.md"
    )
    a = ap.parse_args(argv)
    entries = candidates(a.results, a.since, a.label, REPO_ROOT if a.merged else None)
    if a.cmd == "plan":
        have = set(_run_mark.findall(a.log.read_text() if a.log.exists() else ""))
        for v, _ in entries:
            seen = v["run_id"] in have
            print(f"{'have ' if seen else 'new  '} {v['run_id']} {v['overall']}")
        return 0
    written = append(a.log, entries)
    print(f"appended {len(written)} of {len(entries)} verdicts to {a.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
