"""Append decided A/B verdicts to docs/reports/PERF_TREND.md (MS-151): the block ``ab`` already renders in verdict.md, once per run.

    python -m yunshu_verify.perf_trend_log plan   [--since YYYYMMDD] [--label SUBSTR]   # which verdicts would be appended
    python -m yunshu_verify.perf_trend_log append [--since YYYYMMDD] [--label SUBSTR]   # append them (never rewrites older text)

Only an A/B run that reached a verdict qualifies: base and candidate differ (an A/A noise run is not a trend entry), and the overall is
PASS or FAIL (INCONCLUSIVE and INFRA_ERROR are not measurements). A run is written once: the entry carries ``<!-- yv-run: RUN_ID -->`` and a log
that already has that marker is left alone, so the command is safe to run from a timer. The daily scoreboard has its own appender
(``yunshu_verify.daily append``)."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from . import REPO_ROOT, paths

DECIDED = ("PASS", "FAIL")
PERF_STAGES = ("speed", "speed_long", "speed_ttft_long", "gspec_speed", "conc")

_BLOCK = re.compile(r"## PERF_TREND block\s*\n+```\n(.*?)\n```", re.S)


def _key(side) -> str:
    return str(side.get("key") if isinstance(side, dict) else side)


def is_perf(v: dict) -> bool:
    """A perf verdict: a speed / concurrency stage was decided in it (an identity-only or smoke run is not a trend row)."""
    return any(
        s.get("name") in PERF_STAGES and s.get("status") in DECIDED
        for s in v.get("stages") or []
    )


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


def candidates(
    results: Path,
    since: str = "",
    label: str = "",
    merged_into: Path | None = None,
    perf_only: bool = False,
) -> list[tuple[dict, str]]:
    """(verdict, PERF_TREND block text) for every qualifying run under <results>/ab, oldest first. With ``merged_into`` (a repo), only runs
    whose candidate commit is already on that repo's main (one row per merged perf verdict, nothing for a branch that never landed)."""
    out = []
    for vf in sorted((results / "ab").glob("*/verdict.json")):
        try:
            v = json.loads(vf.read_text())
            md = (vf.parent / "verdict.md").read_text()
        except (OSError, ValueError):
            continue
        if v.get("overall") not in DECIDED or _key(v.get("base")) == _key(
            v.get("cand")
        ):
            continue
        if label and label not in str(v.get("label", "")):
            continue
        if perf_only and not is_perf(v):
            continue
        if merged_into is not None and not is_merged(
            str((v.get("cand") or {}).get("commit") or ""), merged_into
        ):
            continue
        day = time.strftime("%Y%m%d", time.localtime(v.get("ended") or 0))
        if since and day < since:
            continue
        m = _BLOCK.search(md)
        if m:
            out.append((v, m.group(1)))
    out.sort(key=lambda t: t[0].get("ended") or 0)
    return out


def render(v: dict, block: str) -> str:
    day = time.strftime("%Y-%m-%d", time.localtime(v.get("ended") or 0))
    return (
        f"## {day} — verify {v['label']} ({v['overall']})\n\n"
        f"<!-- yv-run: {v['run_id']} -->\n```\n{block}\n```\n"
    )


def append(log: Path, entries: list[tuple[dict, str]]) -> list[str]:
    """Append the entries whose run id is not in the log yet; returns the run ids written."""
    body = log.read_text() if log.exists() else ""
    written = []
    with open(log, "a", encoding="utf-8") as f:
        for v, block in entries:
            if f"<!-- yv-run: {v['run_id']} -->" in body:
                continue
            f.write(
                ("\n" if body and not body.endswith("\n\n") else "") + render(v, block)
            )
            body += render(v, block) + "\n"
            written.append(v["run_id"])
    return written


def sync(repo: Path = REPO_ROOT, results: Path | None = None, since: str | None = None) -> list[str]:
    """What the nightly housekeeping runs on the main checkout: append every merged decided perf verdict of the last 14 days
    that is not yet in docs/reports/PERF_TREND.md (the file is left modified in the working tree for the next commit)."""
    if since is None:
        since = time.strftime("%Y%m%d", time.localtime(time.time() - 14 * 86400))  # never further back: the first nightly must not append the whole store
    log = repo / "docs/reports/PERF_TREND.md"
    if not log.exists():
        return []
    return append(log, candidates(results or paths.RESULTS, since, "", merged_into=repo, perf_only=True))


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
        help="only perf verdicts (a speed / conc stage decided) whose candidate commit is already on this repo's main",
    )
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument(
        "--log", type=Path, default=REPO_ROOT / "docs/reports/PERF_TREND.md"
    )
    a = ap.parse_args(argv)
    entries = candidates(
        a.results, a.since, a.label, REPO_ROOT if a.merged else None, perf_only=a.merged
    )
    if a.cmd == "plan":
        body = a.log.read_text() if a.log.exists() else ""
        for v, _ in entries:
            seen = f"<!-- yv-run: {v['run_id']} -->" in body
            print(f"{'have ' if seen else 'new  '} {v['run_id']} {v['overall']}")
        return 0
    written = append(a.log, entries)
    print(f"appended {len(written)} of {len(entries)} verdicts to {a.log}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
