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
import time
from pathlib import Path
from typing import Any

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
            "run_id": r["run_id"], "measured": r["started"], "environment": {k: fp[k] for k in ("macos", "chip", "mem_gb", *PINS) if k in fp},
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
    text = json.dumps(d, indent=1, sort_keys=True)
    if a.out:
        a.out.write_text(text)
    print(
        f"{len(d['numbers'])} publishable numbers; excluded rows by reason: {json.dumps(d['excluded'])}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
