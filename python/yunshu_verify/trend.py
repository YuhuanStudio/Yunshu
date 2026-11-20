"""Per-commit baselines, regression calls and auto bisect (METHOD_CHANGES M18, M19), CPU only.

``baseline`` is median and MAD of a metric's last N values. A regression is a value beyond ``max(tol, 3 * MAD)`` from the median on TWO
consecutive runs (one outlier is noise). ``cusum`` flags a slow drift the per-run rule never sees. ``bisect_first_bad`` finds the first
bad commit of an ordered list with ``probe(commit) -> bool`` (True = bad), one probe per halving; the CLI's probe is a cand-only A/B
session against the good commit (its base arm is a reference-cache hit), see ``ab_probe``.

    python -m yunshu_verify.trend baseline --metric NAME [--results DIR]
    python -m yunshu_verify.trend bisect --good A --bad B --model ID --suite S --label L
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

K_MAD = 3.0
MIN_HISTORY = 5


def baseline(values: list[float]) -> dict:
    if len(values) < 1:
        raise ValueError("no values")
    med = statistics.median(values)
    mad = statistics.median(abs(v - med) for v in values)
    return {"median": med, "mad": mad, "n": len(values)}


def regression(
    history: list[float],
    recent: list[float],
    tol: float,
    k: float = K_MAD,
    higher_is_worse: bool = False,
) -> dict:
    """``{status, median, mad, limit, beyond}``. ``status`` is REGRESSION when the last two ``recent`` values are both beyond the limit on the
    bad side, WATCH for one, OK for none, and INSUFFICIENT when ``history`` is shorter than MIN_HISTORY (never a pass by itself)."""
    if len(history) < MIN_HISTORY or len(recent) < 1:
        return {"status": "INSUFFICIENT", "n_history": len(history)}
    b = baseline(history)
    limit = max(tol, k * b["mad"])
    sign = 1.0 if higher_is_worse else -1.0
    beyond = [sign * (v - b["median"]) > limit for v in recent]
    last2 = beyond[-2:]
    status = (
        "REGRESSION"
        if len(last2) == 2 and all(last2)
        else "WATCH"
        if beyond[-1]
        else "OK"
    )
    return {"status": status, **b, "limit": limit, "beyond": beyond}


def cusum(
    values: list[float], target: float, slack: float, threshold: float
) -> int | None:
    """Index where the one-sided (downward) cumulative sum of ``target - v - slack`` first exceeds ``threshold``, else None."""
    s = 0.0
    for i, v in enumerate(values):
        s = max(0.0, s + (target - v) - slack)
        if s > threshold:
            return i
    return None


def bisect_first_bad(
    commits: list[str], probe: Callable[[str], bool]
) -> tuple[str, list[tuple[str, bool]]]:
    """``commits`` is oldest -> newest with the last one known bad and the commit before the first one known good. Returns the first bad commit
    and the probes made (at most ceil(log2 n) + 0); ``probe`` raising propagates, so an INFRA probe stops the search instead of steering it."""
    if not commits:
        raise ValueError("no commits")
    lo, hi, log = (
        0,
        len(commits) - 1,
        [],
    )  # the answer is in commits[lo..hi]; commits[hi] is bad
    while lo < hi:
        mid = (lo + hi) // 2
        bad = probe(commits[mid])
        log.append((commits[mid], bad))
        if bad:
            hi = mid
        else:
            lo = mid + 1
    return commits[lo], log


def ab_probe(
    good: str,
    model: str,
    suite: str,
    label: str,
    results: str | None = None,
    repo: Path | None = None,
) -> Callable[[str], bool]:
    """A probe running ``yunshu-verify ab --base good --cand commit`` and waiting; a PASS verdict is good, FAIL is bad, anything else raises."""

    def probe(commit: str) -> bool:
        lab = f"{label}-{commit[:8]}"
        cmd = [
            sys.executable,
            "-m",
            "yunshu_verify",
            "ab",
            "--base",
            good,
            "--cand",
            commit,
            "--model",
            model,
            "--suite",
            suite,
            "--label",
            lab,
            "--detach",
        ]
        if results:
            cmd += ["--results", results]
        out = subprocess.run(
            cmd, capture_output=True, text=True, cwd=repo, check=True
        ).stdout
        run_dir = next(
            line.split("run dir ")[1].split()[0]
            for line in out.splitlines()
            if "run dir " in line
        )
        rc = subprocess.run(
            [sys.executable, "-m", "yunshu_verify", "ab-wait", run_dir], cwd=repo
        ).returncode
        verdict = json.loads((Path(run_dir) / "verdict.json").read_text()).get(
            "verdict"
        )
        if verdict == "PASS":
            return False
        if verdict == "FAIL":
            return True
        raise RuntimeError(
            f"bisect probe {commit[:8]}: verdict {verdict} (rc {rc}), not decisive"
        )

    return probe


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yunshu_verify.trend")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("bisect")
    b.add_argument("--good", required=True)
    b.add_argument("--bad", required=True)
    b.add_argument("--model", required=True)
    b.add_argument("--suite", required=True)
    b.add_argument("--label", required=True)
    b.add_argument("--results")
    b.add_argument("--repo", default=".")
    a = ap.parse_args(argv)
    commits = subprocess.run(
        ["git", "rev-list", "--reverse", "--first-parent", f"{a.good}..{a.bad}"],
        capture_output=True,
        text=True,
        check=True,
        cwd=a.repo,
    ).stdout.split()
    if not commits:
        print("no commits between good and bad")
        return 2
    first, log = bisect_first_bad(
        commits, ab_probe(a.good, a.model, a.suite, a.label, a.results, Path(a.repo))
    )
    print(json.dumps({"first_bad": first, "probes": log}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
