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
import time
from collections.abc import Callable
from pathlib import Path

from . import paths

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
    extra: list[str] | None = None,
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
        cmd += extra or []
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
        vpath = Path(run_dir) / "verdict.json"
        if (
            not vpath.exists()
        ):  # `ab` refused or died before a verdict: its reason is in ab.log
            logp = Path(run_dir) / "ab.log"
            why = logp.read_text()[-400:].strip() if logp.exists() else "no ab.log"
            raise RuntimeError(f"bisect probe {commit[:8]}: no verdict.json ({why})")
        verdict = json.loads(
            vpath.read_text()
        ).get(
            "overall"
        )  # the key verdict.json really has (the first live bisect read "verdict" and could never decide)
        if verdict == "PASS":
            return False
        if verdict == "FAIL":
            return True
        raise RuntimeError(
            f"bisect probe {commit[:8]}: verdict {verdict} (rc {rc}), not decisive"
        )

    return probe


TOL_PCT = 2.0  # the history check's floor (the paired speed tolerance); 3 MAD of a noisy series raises it


# Runtime eras: a series never spans one (an MLX bump moves every tok/s). Runs before the first start are "pre-pin" (b5 read a 27B decode
# "regression" that sat across the MLX main pin, 2026-11-19 19:10 +0800, commit ebcccb1bf). Add a row here for each later runtime move.
ERAS = ((1795086621.0, "mlx-pin-14dc9c673"),)


def era_of(ts: float) -> str:
    name = "pre-pin"
    for start, label in ERAS:
        if ts >= start:
            name = label
    return name


# Measurement-method changes: a series never spans one either (a new pairing rule, cell length or sampler moves a number without a code
# change). Add (start_ts, label) here when the speed method changes; rows before the first start are method "m0".
METHODS: tuple[tuple[float, str], ...] = ()


def method_of(ts: float) -> str:
    name = "m0"
    for start, label in METHODS:
        if ts >= start:
            name = label
    return name


def collect(results: Path) -> list[dict]:
    """M18: one row per (run, arm, speed metric) from every A/B verdict of the store: ``{ts, run, model, metric, unit, commit, arm, env, value}``.
    Only the median of a paired speed cell; a cand arm with an environment of its own is its own series (``env``). Sorted by time."""
    rows, seen = [], set()
    for f in sorted((results / "ab").glob("*/verdict.json")):
        try:
            v = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if not isinstance(v, dict) or v.get("overall") in (None, "INFRA_ERROR"):
            continue
        for st in v.get("stages", []):
            if st.get("name") not in ("speed", "speed_long"):
                continue
            for c in (st.get("numbers") or {}).get("pairs", []) or []:
                for arm, key, envk in (
                    ("base", "base_median", "base_env"),
                    ("cand", "cand_median", "cand_env"),
                ):
                    val = c.get(key)
                    if not isinstance(val, (int, float)):
                        continue
                    env = json.dumps(
                        {**(v.get("env") or {}), **(v.get(envk) or {})}, sort_keys=True
                    )
                    row = {
                        "ts": float(v.get("started") or 0),
                        "run": v.get("run_id"),
                        "model": v.get("model"),
                        "metric": c.get("metric"),
                        "unit": c.get("unit"),
                        "commit": (v.get(arm) or {}).get("commit"),
                        "arm": arm,
                        "env": env,
                        "value": float(val),
                        "era": era_of(float(v.get("started") or 0)),
                        "method": method_of(float(v.get("started") or 0)),
                    }
                    k = (row["run"], arm, row["metric"])
                    if k not in seen:
                        seen.add(k)
                        rows.append(row)
    rows.sort(key=lambda r: r["ts"])
    return rows


def _bucket(n: float | None) -> int:
    """Prompt length class: the next power of two (a 1K and an 8K prompt are never one series)."""
    return 0 if not n else 1 << max(0, int(n) - 1).bit_length()


def collect_diag(results: Path) -> list[dict]:
    """The diagnostic rows (``yunshu_verify.diag``: engine-side tok/s and TTFT of correctness runs) as their own protocol, one row per
    (session, cell, metric, prompt class, concurrency) with the median of its requests. Their metric names start with ``diag:``, so a series
    never mixes them with the paired rows; a dirty tree is left out (its commit is not what ran)."""
    rows: list[dict] = []
    for f in sorted((results / "diag").glob("*.jsonl")):
        try:
            lines = [json.loads(x) for x in f.read_text().splitlines() if x.strip()]
        except (OSError, ValueError):
            continue
        sessions: list[tuple[dict, dict[tuple, list[dict]]]] = []
        for ln in lines:
            if ln.get("kind") == "session":
                sessions.append((ln, {}))
            elif ln.get("kind") == "req" and sessions:
                for metric, unit in (("decode_tps", "tok/s"), ("ttft_ms", "ms")):
                    if ln.get(metric) is not None:
                        k = (
                            ln.get("cell"),
                            metric,
                            unit,
                            _bucket(ln.get("prompt_tokens")),
                            ln.get("concurrency") or 1,
                        )
                        sessions[-1][1].setdefault(k, []).append(ln)
        for head, groups in sessions:
            if head.get("dirty"):
                continue
            ts = float(head.get("ts") or 0)
            for (cell, metric, unit, bucket, conc), reqs in groups.items():
                rows.append(
                    {
                        "ts": ts,
                        "run": head["run_id"],
                        "model": head.get("model"),
                        "metric": f"diag:{head.get('source')}:{cell}:{metric}@p{bucket}c{conc}",
                        "unit": unit,
                        "commit": head.get("commit"),
                        "arm": head.get("arm") or "single",
                        "env": "{}",
                        "value": statistics.median(r[metric] for r in reqs),
                        "era": era_of(ts),
                        "method": method_of(ts),
                        "protocol": "diag",
                        "n": len(reqs),
                        "environment": head.get("env"),
                    }
                )
    rows.sort(key=lambda r: r["ts"])
    return rows


def series(rows: list[dict]) -> dict[tuple, list[dict]]:
    """Series by (model, metric, env, era[, method]): comparable values only (the same model, environment, runtime era and measurement
    method). The method part is left out of the key while it is the initial one, so the key of an unchanged series is stable."""
    out: dict[tuple, list[dict]] = {}
    for r in rows:
        key: tuple = (r["model"], r["metric"], r["env"], r.get("era", ""))
        if r.get("method", "m0") != "m0":
            key += (r["method"],)
        out.setdefault(key, []).append(r)
    return out


def check_series(rs: list[dict], tol_pct: float = TOL_PCT) -> dict:
    """Regression status of one series: the last two values against the median/MAD of the ones before them. A rate (tok/s) is worse when
    lower, a time when higher."""
    vals = [r["value"] for r in rs]
    hist, recent = vals[:-2], vals[-2:]
    if not hist:
        return {"status": "INSUFFICIENT", "n_history": 0}
    tol = tol_pct / 100.0 * statistics.median(hist)
    res = regression(hist, recent, tol, higher_is_worse=(rs[-1].get("unit") != "tok/s"))
    return {**res, "last_commit": rs[-1]["commit"], "last": vals[-1]}


def _main_ref(repo: str | Path) -> str:
    """The ref whose history counts as the baseline: the local main, else origin/main, else the checked-out HEAD (a CI tag checkout
    has no branch at all)."""
    for ref in ("main", "origin/main"):
        found = subprocess.run(
            ["git", "rev-parse", "--verify", "--quiet", ref + "^{commit}"],
            capture_output=True,
            cwd=repo,
        )
        if found.returncode == 0:
            return ref
    return "HEAD"


def refresh(
    results: Path,
    repo: str | Path = ".",
    min_n: int = MIN_HISTORY,
    all_commits: bool = False,
) -> dict:
    """Rewrite ``<results>/trend/history.jsonl`` and ``status.json`` from every A/B verdict and check every series; returns
    ``{rows, series, found, flagged}``. Only commits on the repo's main count unless ``all_commits`` (a branch experiment is not a baseline)."""
    rows = collect(results) + collect_diag(results)
    if not all_commits:
        on_main = set(
            subprocess.run(
                ["git", "rev-list", _main_ref(repo)],
                capture_output=True,
                text=True,
                check=True,
                cwd=repo,
            ).stdout.split()
        )
        rows = [r for r in rows if r["commit"] in on_main]
    out = results / "trend"
    out.mkdir(parents=True, exist_ok=True)
    (out / "history.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    grouped = series(rows)
    found = {}
    for k, rs in grouped.items():
        if len(rs) >= min_n + 2:
            found["|".join(k)[:140]] = {**check_series(rs), "key": list(k)}
    (out / "status.json").write_text(json.dumps(found, indent=1))
    bad = {n: v for n, v in found.items() if v["status"] in ("REGRESSION", "WATCH")}
    return {"rows": rows, "series": grouped, "found": found, "flagged": bad}


def _context(key: tuple, grouped: dict, tol_pct: float) -> list[str]:
    """What a person must know before reading a flag as a code regression: the runtime era and method it was measured in, and whether the
    same (model, metric, env) sat at a different level in an earlier era or method."""
    era = key[3]
    notes = [
        f"measured in runtime era {era}"
        + (f", method {key[4]}" if len(key) > 4 else "")
    ]
    cur = statistics.median(r["value"] for r in grouped[key])
    for other, rs in grouped.items():
        if other[:3] != key[:3] or other == key:
            continue
        a = statistics.median(r["value"] for r in rs)
        if a and abs(a - cur) / a * 100.0 > tol_pct:
            if other[3] != era:
                what, label = "runtime era", other[3]
            else:
                what, label = (
                    "measurement method",
                    (other[4] if len(other) > 4 else "m0"),
                )
            notes.append(
                f"the same metric had median {a:g} in an earlier {what} ({label}) against {cur:g} now: a level shift at that boundary, not only a per-commit change"
            )
    return notes


def events(state: dict, grouped: dict, flagged: dict, seed: bool) -> list[dict]:
    """The REGRESSION flags not reported before (``state`` = {name: last_commit} already reported, updated in place). ``seed`` records the
    current flags without reporting them (the first refresh of a store must not wake anyone for what is already known)."""
    out = []
    for name, v in flagged.items():
        if (
            v["status"] != "REGRESSION"
            or state.get(name) == v["last_commit"]
            or str(v["key"][1]).startswith(
                "diag:"
            )  # diagnostic rows are unpaired: they show in the history, they never wake anyone
        ):
            continue
        state[name] = v["last_commit"]
        if seed:
            continue
        key = tuple(v["key"])
        out.append(
            {
                "model": key[0],
                "metric": key[1],
                "commit": v["last_commit"],
                "last": v["last"],
                "median": v["median"],
                "limit": v["limit"],
                "notes": _context(key, grouped, TOL_PCT),
            }
        )
    return out


def report_regressions(
    results: Path, repo: str | Path = ".", all_commits: bool = False
) -> list[dict]:
    """Regenerate the trend and queue one unread digest (severity 3, which the lead's line_watch wakes on) per new REGRESSION flag."""
    from . import digest

    r = refresh(results, repo, all_commits=all_commits)
    sp = results / "trend" / "emitted.json"
    seed = not sp.exists()
    try:
        state = {} if seed else json.loads(sp.read_text())
    except (OSError, ValueError):
        state = {}
    evs = events(state, r["series"], r["flagged"], seed)
    sp.write_text(json.dumps(state, indent=1))
    q = results / digest.QUEUE_DIR
    for e in evs:
        q.mkdir(parents=True, exist_ok=True)
        rid = f"trend-{e['model']}-{e['metric']}-{str(e['commit'])[:9]}".replace(
            "/", "_"
        ).replace("@", "_")
        path = q / f"{rid}.md"
        path.write_text(
            f"# trend REGRESSION: {e['model']} {e['metric']}\n\n- last {e['last']:g} vs median {e['median']:.2f} "
            f"(limit {e['limit']:.2f}) at {str(e['commit'])[:9]}\n"
            + "".join(f"- {n}\n" for n in e["notes"])
        )
        with open(q / "UNREAD.jsonl", "a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    {
                        "event": "unread",
                        "id": rid,
                        "ts": time.time(),
                        "severity": 3,
                        "overall": "REGRESSION",
                        "title": f"trend REGRESSION {e['model']} {e['metric']} at {str(e['commit'])[:9]}; "
                        + "; ".join(e["notes"]),
                        "path": str(path),
                    }
                )
                + "\n"
            )
    return evs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yunshu_verify.trend")
    sub = ap.add_subparsers(dest="cmd", required=True)
    h = sub.add_parser(
        "history",
        help="write <results>/trend/history.jsonl from the A/B verdicts and check every series",
    )
    h.add_argument(
        "--results",
        type=Path,
        default=paths.RESULTS,
    )
    h.add_argument("--min-n", type=int, default=MIN_HISTORY)
    h.add_argument(
        "--repo",
        default=".",
        help="git checkout whose main branch decides which commits count (a branch experiment is not a baseline)",
    )
    h.add_argument("--all-commits", action="store_true")
    b = sub.add_parser("bisect")
    b.add_argument("--good", required=True)
    b.add_argument("--bad", required=True)
    b.add_argument("--model", required=True)
    b.add_argument("--suite", required=True)
    b.add_argument("--label", required=True)
    b.add_argument("--results")
    b.add_argument("--repo", default=".")
    b.add_argument(
        "--ab-arg",
        action="append",
        default=[],
        help="an extra argument of every probe's `ab` (repeatable, e.g. --ab-arg=--no-refequiv)",
    )
    a = ap.parse_args(argv)
    if a.cmd == "history":
        r = refresh(a.results, a.repo, a.min_n, a.all_commits)
        rows, bad, found = r["rows"], r["flagged"], r["found"]
        print(
            f"{len(rows)} rows, {len(r['series'])} series, {len(found)} with history; {len(bad)} flagged"
        )
        for name, v in bad.items():
            print(
                f"  {v['status']} {name}: last {v['last']} vs median {v['median']:.2f} (limit {v['limit']:.2f}) at {str(v['last_commit'])[:9]}"
            )
        return 0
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
        commits,
        ab_probe(a.good, a.model, a.suite, a.label, a.results, Path(a.repo), a.ab_arg),
    )
    print(json.dumps({"first_bad": first, "probes": log}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
