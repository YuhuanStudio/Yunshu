"""Public benchmark data from the results store: only numbers that meet the public bar, each with its method and a command that repeats it.

The bar (every clause is checked per metric row, and a row that fails keeps only an internal reason):
  * interleaved paired protocol (``protocol = paired``: ABBA blocks on resident servers, engine-side numbers) with at least MIN_PAIRS pairs;
  * a decided metric (verdict ok / improvement / regression, not inconclusive, drift or invalid) whose interval half-width (MDE) is at most MAX_MDE_PCT;
  * a clean environment measured live (never a backfill: power, thermal and load are not recoverable afterwards): on AC power, not throttled,
    load average at most LOAD_MAX;
  * pinned versions: the MLX package versions are recorded;
  * the candidate tree was not dirty, and the run was not an infrastructure error.
Everything else stays an internal diagnostic: ``excluded`` counts the reasons, the lead's digest carries the detail."""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from typing import Any, cast

MIN_PAIRS = 10
MAX_MDE_PCT = 3.0
LOAD_MAX = 6.0
DECIDED = ("ok", "improvement", "regression")
PINS = ("mlx", "mlx_lm", "mlx_vlm")

METHOD = (
    "Both builds stay resident on one machine and answer interleaved single requests (the order alternates every block, ABBA); the servers restart "
    "in reversed order between residencies so a load-order bias cancels. Every number is the engine's own header (X-Yunshu-Decode-Tps / TTFT), "
    "not a client clock. The interval is the cluster-robust bootstrap interval of the paired difference over the residencies."
)


def env_problems(fp: dict | None, source: str | None) -> list[str]:
    """Why an environment fingerprint is not clean enough to publish from (empty: clean)."""
    if source != "live" or not fp:
        return [
            "environment not measured live (a backfill cannot recover power, thermal and load)"
        ]
    out = []
    if fp.get("power") != "AC":
        out.append("not on AC power")
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", str(fp.get("thermal") or ""))
    if m and int(m.group(1)) < 100:
        out.append("CPU throttled")
    if (fp.get("load1") or 0) > LOAD_MAX:
        out.append("host loaded")
    missing = [p for p in PINS if not fp.get(p)]
    if missing:
        out.append("versions not pinned: " + ", ".join(missing))
    return out


def row_problems(r: dict, fp: dict | None, source: str | None) -> list[str]:
    out = []
    if r["protocol"] != "paired":
        out.append("not the interleaved paired protocol")
    if (r["n"] or 0) < MIN_PAIRS:
        out.append(f"fewer than {MIN_PAIRS} pairs")
    if r["verdict"] not in DECIDED:
        out.append(f"verdict {r['verdict']}")
    if r["mde_pct"] is None or r["mde_pct"] > MAX_MDE_PCT:
        out.append(f"interval wider than {MAX_MDE_PCT}%")
    if r["cand_dirty"]:
        out.append("candidate tree dirty")
    if r["overall"] == "INFRA_ERROR":
        out.append("infrastructure error")
    return out + env_problems(fp, source)


def repro(r: dict) -> str:
    env = "".join(
        f" --env {k}={v}"
        for k, v in sorted((json.loads(r["shared_env"] or "{}")).items())
    )
    env += "".join(
        f" --cand-env {k}={v}"
        for k, v in sorted((json.loads(r["cand_env"] or "{}")).items())
    )
    env += "".join(
        f" --base-env {k}={v}"
        for k, v in sorted((json.loads(r["base_env"] or "{}")).items())
    )
    return f"yunshu-verify ab --base {str(r['base'])[:12]} --cand {str(r['cand'])[:12]} --model {r['model']} --suite {r['suite']} --label repro{env}"


def build(db) -> dict[str, Any]:
    db.row_factory = None
    cur = db.execute(
        "SELECT m.run_id, m.stage, m.metric, m.protocol, m.unit, m.base_median, m.cand_median, m.delta_pct, m.ci_lo, m.ci_hi, m.mde_pct, m.n, "
        "m.verdict, m.resident, r.model, r.suite, r.base, r.cand, r.cand_dirty, r.overall, r.shared_env, r.cand_env, r.base_env, r.started, e.fingerprint, e.source "
        "FROM ab_metrics m JOIN ab_runs r USING (run_id) LEFT JOIN env e USING (run_id) ORDER BY r.started"
    )
    cols = [c[0] for c in cur.description]
    published: list[dict] = []
    excluded: dict[str, int] = {}
    for row in cur.fetchall():
        r = dict(zip(cols, row, strict=True))
        fp = json.loads(r["fingerprint"]) if r["fingerprint"] else None
        problems = row_problems(r, fp, r["source"])
        if problems:
            for p in problems:
                excluded[p] = excluded.get(p, 0) + 1
            continue
        published.append({
            "model": r["model"], "metric": r["metric"], "unit": r["unit"], "stage": r["stage"],
            "base": {"commit": r["base"], "median": r["base_median"]}, "candidate": {"commit": r["cand"], "median": r["cand_median"]},
            "delta_pct": r["delta_pct"], "ci_pct": [r["ci_lo"], r["ci_hi"]], "pairs": r["n"], "resident": bool(r["resident"]),
            "run_id": r["run_id"], "measured": r["started"], "environment": {k: cast(dict, fp)[k] for k in ("macos", "chip", "mem_gb", *PINS) if k in cast(dict, fp)},
            "method": METHOD, "repro": repro(r),
        })  # fmt: skip
    return {"generated": time.time(), "bar": {"min_pairs": MIN_PAIRS, "max_mde_pct": MAX_MDE_PCT, "load_max": LOAD_MAX, "env": "live, AC, not throttled, pinned MLX versions"},
            "numbers": published, "excluded": dict(sorted(excluded.items(), key=lambda kv: -kv[1]))}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    import argparse
    import sys

    from .store import ResultStore

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    st = ResultStore(a.root)
    d = build(st.db)
    d["fullcmp"] = build_fullcmp(st.db)
    text = json.dumps(d, indent=1, sort_keys=True)
    if a.out:
        a.out.write_text(text)
    print(
        f"{len(d['numbers'])} publishable numbers; excluded rows by reason: {json.dumps(d['excluded'])}",
        file=sys.stderr,
    )
    return 0


# -- cross-engine comparisons (the fullcmp harness) -----------------------------------------------------------------------------
MIN_REPS = 3
MAX_SWAP_GROWTH_GB = 1.0
LATEST_MAX_AGE_DAYS = 14
LATEST_FILE = Path(__file__).with_name("competitor_latest.json")
FULLCMP_METHOD = (
    "Each engine is launched fresh (one server per cell) on an otherwise idle machine after a quiet-machine gate, with its release date and binary hash "
    "recorded. The engines run in rotated order across reps, so no engine always goes first or last; the number is the median over at least three "
    "reps with the median absolute deviation. Decode speed excludes the first token; the spec mode each engine engaged is checked against the one "
    "requested. Every engine runs its lossless configuration (exact KV and recurrent-state caches, no INT8-activation prefill, spec/DFlash/MTP and "
    "prefix caches on); a lossy option such as Splash's int8 cached states (--cached-states int8, its default) can differ at near ties, is not "
    "measured here, and would be reported as a separate row. Splash 1.7.1 additionally runs with bf16 activations (its default rounds them to 8 bits on "
    "M5) and every draft row verified (its default lets greedy outputs differ from run to run), and with its Neural Engine FFN split off "
    "(--disable-ane): the 1.7.1 server exits at start with the split in this harness, and Splash's own start line puts the split at 3.6% of a prefill layer."
)


def family(engine: str) -> str:
    """``tf-1.2.1`` -> ``tf``; ``llama-cpp-b12061`` -> ``llama-cpp``; ``yunshu-pb2`` stays (it is ours)."""
    return re.sub(r"-(?:\d[\w.]*|b\d+)$", "", engine)


def latest_problems(
    engine: str, version: str | None, latest: dict | None, today: float | None = None
) -> list[str]:
    """Empty when ``version`` is the latest release of this engine's family and the check is recent. Our own engines are not checked."""
    if engine.startswith("yunshu"):
        return []
    if not latest or not latest.get("checked"):
        return [
            "latest competitor release not verified (competitor_latest.json has no check date)"
        ]
    import datetime

    age = (
        (today or time.time())
        - datetime.datetime.fromisoformat(latest["checked"]).timestamp()
    ) / 86400
    if age > LATEST_MAX_AGE_DAYS:
        return [
            f"latest-release check is {age:.0f} days old (limit {LATEST_MAX_AGE_DAYS})"
        ]
    want = (latest.get("engines") or {}).get(family(engine), {}).get("latest")
    if not want:
        return [f"no verified latest release for {family(engine)}"]
    if str(version) != str(want):
        return [f"{engine} {version} is not the latest release ({want})"]
    return []


def schedule_interleaved(runs: list[tuple[float, str]]) -> bool:
    """Runs of several engines (start time, engine): interleaved when the order is not one block per engine."""
    order = [e for _, e in sorted(runs)]
    blocks = 1 + sum(1 for a, b in zip(order, order[1:], strict=False) if a != b)
    return len(set(order)) >= 2 and blocks > len(set(order))


def build_fullcmp(
    db, latest: dict | None = None, today: float | None = None
) -> dict[str, Any]:
    """Comparison rows ``(context, kind, concurrency, metric)`` with every engine that meets the bar; a row needs two or more engines."""
    import collections

    if latest is None and LATEST_FILE.exists():
        latest = json.loads(LATEST_FILE.read_text())
    try:
        rows = db.execute(
            "SELECT engine, version, release_date, binary_sha, model, weights, cell, ctx, conc, kind, metric, unit, rep, trial, value, job_id, job_start, "
            "contended, gpu_exclusive, quiet_ok, swap_growth_gb, spec_engaged, spec_expected, harness_dirty FROM fullcmp_samples"
        ).fetchall()
    except Exception:  # noqa: BLE001  no fullcmp table yet
        return {"comparisons": [], "excluded": {}}
    cols = ["engine", "version", "release_date", "binary_sha", "model", "weights", "cell", "ctx", "conc", "kind", "metric", "unit", "rep", "trial", "value", "job_id", "job_start", "contended", "gpu_exclusive", "quiet_ok", "swap_growth_gb", "spec_engaged", "spec_expected", "harness_dirty"]  # fmt: skip
    by: dict[tuple, dict[str, list[dict]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for r in rows:
        d = dict(zip(cols, r, strict=True))
        by[(d["ctx"], d["kind"], d["conc"], d["metric"])][d["engine"]].append(d)
    excluded: dict[str, int] = {}

    def drop(why: str) -> None:
        excluded[why] = excluded.get(why, 0) + 1

    out = []
    for (ctx, kind, conc, metric), engines in sorted(
        by.items(), key=lambda kv: tuple(str(x) for x in kv[0])
    ):
        keep: dict[str, list[dict]] = {}
        for eng, ss in engines.items():
            problems = []
            if len({s["rep"] for s in ss}) < MIN_REPS:
                problems.append(f"fewer than {MIN_REPS} reps")
            if any(s["contended"] or not s["gpu_exclusive"] for s in ss):
                problems.append("contended or not GPU-exclusive")
            if any(s["quiet_ok"] == 0 for s in ss):
                problems.append("quiet-machine gate failed")
            if any((s["swap_growth_gb"] or 0) > MAX_SWAP_GROWTH_GB for s in ss):
                problems.append("swap grew during the run")
            if any(
                s["spec_expected"] and s["spec_engaged"] != s["spec_expected"]
                for s in ss
            ):
                problems.append("expected spec mode not proven engaged")
            if any(
                s["harness_dirty"] or not s["binary_sha"] or not s["release_date"]
                for s in ss
            ):
                problems.append(
                    "provenance missing (dirty harness, binary hash or release date)"
                )
            problems += latest_problems(eng, ss[0]["version"], latest, today)
            for p in problems:
                drop(f"{eng}: {p}")
            if not problems:
                keep[eng] = ss
        if len(keep) < 2:
            if keep:
                drop("comparison has a single qualifying engine")
            continue
        if not any(e.startswith("yunshu") for e in keep) or all(
            e.startswith("yunshu") for e in keep
        ):
            drop("comparison is not between Yunshu and a competitor")
            continue
        if not schedule_interleaved(
            [(s["job_start"] or 0, e) for e, ss in keep.items() for s in ss]
        ):
            drop("engines not interleaved across reps")
            continue
        engs = {}
        for e, ss in keep.items():
            vals = [s["value"] for s in ss]
            med = statistics.median(vals)
            engs[e] = {"median": med, "mad": statistics.median([abs(v - med) for v in vals]), "reps": len({s["rep"] for s in ss}), "version": ss[0]["version"],
                       "release_date": ss[0]["release_date"], "binary_sha256": ss[0]["binary_sha"], "weights": ss[0]["weights"]}  # fmt: skip
        first = next(iter(keep.values()))[0]
        label = f"{ctx // 1024}K" if ctx and ctx % 1024 == 0 else str(ctx)
        out.append({"context_tokens": ctx, "kind": kind, "concurrency": conc, "metric": metric, "unit": first["unit"], "engines": engs, "method": FULLCMP_METHOD,
                    "repro": f"python scripts/research/fullcmp_run.py --batch B1 --manifest <manifest.jsonl> --cells '\\.{label}\\.c{conc}\\.{kind}\\.'"})  # fmt: skip
    return {
        "comparisons": out,
        "excluded": dict(sorted(excluded.items(), key=lambda kv: -kv[1])),
    }


if __name__ == "__main__":
    import sys

    sys.exit(main())
