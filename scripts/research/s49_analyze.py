"""SPEC-49 analysis: compare the two probe arms (main vs fix) and print the READY tables.

    s49_analyze.py --main OUT_DIR --fix OUT_DIR

Reads each arm's iterations.jsonl + server.log and prints:
  - per-phase TTFT distributions (n/min/med/p90/max/mean) for both arms and the delta,
  - the wired-limit raise/release line counts per arm (arm A raises once per iteration, arm B none),
  - the collision correlation: for each targeted/uniform iteration, whether a "wired limit raised"
    log timestamp starts within the arrival's wait window (raise started at or just before the
    request arrived and the request waited behind it on the MLX thread).
Log timestamps are parsed leniently (ISO or "HH:MM:SS,mmm"); without them the correlation falls
back to counts only.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

RAISE_RE = re.compile(r"wired limit raised")
RELEASE_RE = re.compile(r"released the wired limit")
# 2026-12-16 13:20:11,123 or 2026-12-16T13:20:11.123
TS_FULL = re.compile(r"(\d{4})-(\d{2})-(\d{2})[ T](\d{2}):(\d{2}):(\d{2})[,.](\d{1,6})")
# 13:20:11,123 (no date: the run's own day, anchored on the analysis clock)
TS_TIME = re.compile(r"(?<![\d.])(\d{2}):(\d{2}):(\d{2})[,.](\d{1,6})(?![\d.])")


def _frac(digits: str) -> float:
    """The matched fraction digits as a 0-1 second, keeping leading zeros ("050" -> 0.0005)."""
    return int(digits.ljust(6, "0")[:6]) / 1e6


def _epoch_from_line(line: str, day_anchor: float) -> float | None:
    m = TS_FULL.search(line)
    if m:
        y, mo, d, hh, mm, ss = (int(m.group(i)) for i in range(1, 7))
        try:
            return time.mktime((y, mo, d, hh, mm, ss, 0, 0, -1)) + _frac(m.group(7))
        except (OverflowError, ValueError):
            return None
    m = TS_TIME.search(line)
    if m:
        hh, mm, ss = int(m.group(1)), int(m.group(2)), int(m.group(3))
        lt = time.localtime(day_anchor)
        return time.mktime(
            (lt.tm_year, lt.tm_mon, lt.tm_mday, hh, mm, ss, 0, 0, -1)
        ) + _frac(m.group(4))
    return None


def _load_arm(d: Path) -> dict:
    recs = [
        json.loads(line)
        for line in (d / "iterations.jsonl").read_text().splitlines()
        if line.strip()
    ]
    log = (
        (d / "server.log").read_text(errors="replace").splitlines()
        if (d / "server.log").exists()
        else []
    )
    raises = [ln for ln in log if RAISE_RE.search(ln)]
    releases = [ln for ln in log if RELEASE_RE.search(ln)]
    anchor = time.time()
    raise_ts = [
        t for t in (_epoch_from_line(ln, anchor) for ln in raises) if t is not None
    ]
    summary = (
        json.loads((d / "summary.json").read_text())
        if (d / "summary.json").exists()
        else {}
    )
    return {
        "recs": recs,
        "raises": len(raises),
        "releases": len(releases),
        "raise_ts": raise_ts,
        "summary": summary,
    }


def _stats(vals: list[float]) -> dict:
    if not vals:
        return {"n": 0}
    s = sorted(vals)
    return {
        "n": len(vals),
        "min": round(s[0], 4),
        "med": round(statistics.median(vals), 4),
        "p90": round(s[min(len(s) - 1, max(0, int(round(0.9 * len(s))) - 1))], 4),
        "max": round(s[-1], 4),
        "mean": round(statistics.fmean(vals), 4),
    }


def _phase_rows(recs: list[dict], phase: str, gap: float | None = None) -> list[dict]:
    out = []
    for r in recs:
        if r.get("phase") != phase:
            continue
        if gap is not None and r.get("gap_s") != round(gap, 3):
            continue
        if r.get("ttft_s") is not None:
            out.append(r)
    return out


def _fmt(name: str, st: dict) -> str:
    if not st.get("n"):
        return f"{name}: no data"
    return (
        f"{name}: n={st['n']} min={st['min']:.3f} med={st['med']:.3f} "
        f"p90={st['p90']:.3f} max={st['max']:.3f} mean={st['mean']:.3f}"
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True, type=Path)
    ap.add_argument("--fix", required=True, type=Path)
    a = ap.parse_args()
    A = _load_arm(a.main)  # before: main, the beat raises
    B = _load_arm(a.fix)  # after: the fix, the beat never raises

    print(f"arm A (main): raises={A['raises']} releases={A['releases']}")
    print(f"arm B (fix):  raises={B['raises']} releases={B['releases']}")
    print()

    phases = [
        ("arrival_uniform", None),
        ("arrival_targeted", None),
        ("gap_ladder", 2.0),
        ("gap_ladder", 5.0),
        ("gap_ladder", 10.0),
    ]
    for phase, gap in phases:
        name = phase + (f"@{gap:g}s" if gap else "")
        ra = _phase_rows(A["recs"], phase, gap)
        rb = _phase_rows(B["recs"], phase, gap)
        sa = _stats([r["ttft_s"] for r in ra])
        sb = _stats([r["ttft_s"] for r in rb])
        print(_fmt(f"A {name}", sa))
        print(_fmt(f"B {name}", sb))
        if sa.get("n") and sb.get("n"):
            print(
                f"  delta med={sb['med'] - sa['med']:+.3f}s p90={sb['p90'] - sa['p90']:+.3f}s "
                f"max={sb['max'] - sa['max']:+.3f}s"
            )
        # collision correlation for the arrival phases: the raise runs on the MLX thread and the
        # request's work queues behind it — the raise may start just before OR just after the
        # arrival (the drain lags the warm response by tens to hundreds of ms), so the window is
        # [send-0.45, send+0.6]
        if phase.startswith("arrival") and A["raise_ts"]:
            hit = 0
            for r in ra:
                send = r.get("send_ts")
                if send is None:
                    continue
                if any(send - 0.45 <= t <= send + 0.6 for t in A["raise_ts"]):
                    hit += 1
            print(
                f"  A iterations with a raise overlapping the arrival window: {hit}/{len(ra)}"
            )
        print()

    # outcome-3 decision helper: the ladder medians, main vs fix
    print("outcome-3 ladder (follow-up TTFT medians, s):")
    for gap in (2.0, 5.0, 10.0):
        ra = _phase_rows(A["recs"], "gap_ladder", gap)
        rb = _phase_rows(B["recs"], "gap_ladder", gap)
        ma = _stats([r["ttft_s"] for r in ra]).get("med")
        mb = _stats([r["ttft_s"] for r in rb]).get("med")
        if ma is not None and mb is not None:
            print(f"  gap {gap:g}s: main={ma:.3f} fix={mb:.3f} delta={mb - ma:+.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
