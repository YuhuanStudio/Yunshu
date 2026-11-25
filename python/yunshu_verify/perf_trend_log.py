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
import time
from pathlib import Path

from . import REPO_ROOT, paths

DECIDED = ("PASS", "FAIL")
_BLOCK = re.compile(r"## PERF_TREND block\s*\n+```\n(.*?)\n```", re.S)


def _key(side) -> str:
    return str(side.get("key") if isinstance(side, dict) else side)


def candidates(
    results: Path, since: str = "", label: str = ""
) -> list[tuple[dict, str]]:
    """(verdict, PERF_TREND block text) for every qualifying run under <results>/ab, oldest first."""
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("plan", "append"))
    ap.add_argument(
        "--since",
        default="",
        help="YYYYMMDD: only runs that ended on or after this day",
    )
    ap.add_argument("--label", default="")
    ap.add_argument("--results", type=Path, default=paths.RESULTS)
    ap.add_argument(
        "--log", type=Path, default=REPO_ROOT / "docs/reports/PERF_TREND.md"
    )
    a = ap.parse_args(argv)
    entries = candidates(a.results, a.since, a.label)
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
