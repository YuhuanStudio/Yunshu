"""Auto-digest: when a run lands, compare it with the trend of the same (model, metric) and write what a person should look at into an unread
queue, so no result lands unread.

A digest has findings of five kinds: ``regression`` (a metric's own verdict), ``anomaly`` (the candidate's median is far from that metric's
history), ``noise`` (an interval too wide to decide, a rounds-protocol noise above the bound), ``inconclusive`` (the stage's reasons, by cause)
and ``env`` (the host was throttled, on battery, loaded or swapping while it measured). The queue is a directory of markdown files plus
``UNREAD.jsonl`` (one line per digest; ``mark_read`` appends a ``read`` line, so the log stays append-only). The lead's watcher reads that file."""

from __future__ import annotations

import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

MIN_HISTORY = 5  # prior runs of a metric before its median is a trend
ANOMALY_Z = 4.0  # robust z of the candidate's median against the history
NOISE_PCT = 5.0  # the rounds-protocol bound (ab.NOISE_MAX_PCT)
LOAD_MAX = 6.0  # load average above this while measuring
QUEUE_DIR = "digests"
SEVERITY = {"regression": 3, "anomaly": 2, "env": 2, "noise": 1, "inconclusive": 1}


def cause_of(reason: str) -> str:
    """The class of an INCONCLUSIVE reason (the 11-24 census): the same causes, named."""
    if reason.startswith("ENV:"):
        return "host busy during the measurement (voided, not noise)"
    if "noise" in reason and "above" in reason:
        return "rounds-protocol noise above the bound"
    if "not decided" in reason:
        m = re.search(r"stopped: ([a-z ]+)", reason)
        return "paired interval undecided (" + (m.group(1).strip() if m else "?") + ")"
    if "drift" in reason.lower():
        return "drift"
    if "contended" in reason or "paused" in reason:
        return "job contended or paused"
    if "canary" in reason:
        return "canary out of band"
    if "all N/A" in reason:
        return "no cell ran (all N/A)"
    return "other"


def _history(db, model: str, metric: str, run_id: str, started: float) -> list[float]:
    rows = db.execute(
        "SELECT m.cand_median FROM ab_metrics m JOIN ab_runs r USING (run_id) "
        "WHERE r.model=? AND m.metric=? AND m.run_id<>? AND r.started<? AND m.cand_median IS NOT NULL AND r.overall IN ('PASS','FAIL') "
        "ORDER BY r.started DESC LIMIT 30",
        (model, metric, run_id, started),
    ).fetchall()
    return [r[0] for r in rows]


def robust_z(x: float, hist: list[float]) -> float | None:
    if len(hist) < MIN_HISTORY:
        return None
    med = statistics.median(hist)
    mad = statistics.median([abs(h - med) for h in hist]) * 1.4826
    return None if mad == 0 else (x - med) / mad


def env_findings(fp: dict | None) -> list[str]:
    out = []
    fp = fp or {}
    if fp.get("power") == "battery":
        out.append("the host was on battery")
    th = str(fp.get("thermal") or "")
    m = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", th)
    if m and int(m.group(1)) < 100:
        out.append(f"the CPU was throttled to {m.group(1)} %")
    if (fp.get("load1") or 0) > LOAD_MAX:
        out.append(f"load average {fp['load1']} while measuring")
    return out


def build(db, run_id: str) -> dict[str, Any] | None:
    r = db.execute(
        "SELECT label, model, suite, base, cand, overall, started FROM ab_runs WHERE run_id=?",
        (run_id,),
    ).fetchone()
    if not r:
        return None
    label, model, suite, base, cand, overall, started = r
    findings: list[dict] = []
    for stage, status, reasons in db.execute(
        "SELECT stage, status, reasons FROM ab_stages WHERE run_id=?", (run_id,)
    ):
        if status == "INCONCLUSIVE":
            for reason in json.loads(reasons or "[]"):
                findings.append(
                    {
                        "kind": "inconclusive",
                        "what": f"{stage}: {cause_of(reason)}",
                        "detail": reason[:300],
                    }
                )
        elif status in ("FAIL", "INFRA"):
            for reason in json.loads(reasons or "[]")[:3]:
                findings.append(
                    {
                        "kind": "regression" if status == "FAIL" else "inconclusive",
                        "what": f"{stage} {status}",
                        "detail": reason[:300],
                    }
                )
    for metric, protocol, verdict, delta, mde, noise, n, tol, cmed in db.execute(
        "SELECT metric, protocol, verdict, delta_pct, mde_pct, noise_pct, n, tol_pct, cand_median FROM ab_metrics WHERE run_id=?",
        (run_id,),
    ):
        if verdict == "regression":
            findings.append(
                {
                    "kind": "regression",
                    "what": f"{metric} {delta:+.1f}% (tolerance {tol})",
                    "detail": f"{n} {protocol} samples",
                }
            )
        if protocol == "rounds" and noise is not None and noise > NOISE_PCT:
            findings.append(
                {
                    "kind": "noise",
                    "what": f"{metric} noise +-{noise:.1f}% (bound {NOISE_PCT})",
                    "detail": "rounds protocol: no verdict possible",
                }
            )
        if protocol == "paired" and verdict == "inconclusive" and mde is not None:
            if (
                tol is not None
                and mde <= tol
                and delta is not None
                and abs(delta) > mde
            ):
                # a real effect (its interval excludes zero) that is not provably beyond the tolerance: not noise
                findings.append(
                    {
                        "kind": "inconclusive",
                        "what": f"{metric} {delta:+.1f}% is real but near the tolerance {tol}% (interval +-{mde:.1f}% after {n} pairs)",
                        "detail": f"the interval excludes 0 and straddles {tol}%: it is decided as a regression only when the effect exceeds {tol + mde:.1f}%",
                    }
                )
            else:
                findings.append(
                    {
                        "kind": "noise",
                        "what": f"{metric} MDE {mde:.1f}% after {n} pairs",
                        "detail": "interval wider than the tolerance allows"
                        if tol is None or mde > tol
                        else "interval narrow, effect inside it: indistinguishable from zero",
                    }
                )
        if cmed is not None:
            z = robust_z(
                cmed, _history(db, model, metric, run_id, started or time.time())
            )
            if z is not None and abs(z) > ANOMALY_Z:
                findings.append(
                    {
                        "kind": "anomaly",
                        "what": f"{metric} candidate median {cmed:g} is {z:+.1f} robust sigma from its history",
                        "detail": "same model, earlier PASS/FAIL runs",
                    }
                )
    env = db.execute(
        "SELECT fingerprint, source FROM env WHERE run_id=?", (run_id,)
    ).fetchone()
    if env and env[1] == "live":
        findings += [
            {"kind": "env", "what": w, "detail": "environment fingerprint"}
            for w in env_findings(json.loads(env[0]))
        ]
    findings.sort(key=lambda f: -SEVERITY[f["kind"]])
    return {"run_id": run_id, "label": label, "model": model, "suite": suite, "base": base, "cand": cand, "overall": overall, "findings": findings,
            "severity": max((SEVERITY[f["kind"]] for f in findings), default=0)}  # fmt: skip


def render(d: dict) -> str:
    lines = [
        f"# {d['label']}: {d['overall']}",
        "",
        f"- run {d['run_id']}; model {d['model']}; suite {d['suite']}",
        f"- base {str(d['base'])[:9]} -> cand {str(d['cand'])[:9]}",
        "",
    ]
    if not d["findings"]:
        lines.append(
            "Nothing to look at: no regression, anomaly, noise or environment finding."
        )
    for f in d["findings"]:
        lines.append(f"- **{f['kind']}**: {f['what']} ({f['detail']})")
    return "\n".join(lines) + "\n"


def publish(root: Path, d: dict) -> Path:
    """Write the digest file and append it to the unread queue."""
    q = root / QUEUE_DIR
    q.mkdir(parents=True, exist_ok=True)
    path = q / f"{d['run_id']}.md"
    path.write_text(render(d), encoding="utf-8")
    with open(q / "UNREAD.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "unread", "id": d["run_id"], "ts": time.time(), "severity": d["severity"], "overall": d["overall"],
                            "title": f"{d['label']}: {d['overall']}, {len(d['findings'])} finding(s)", "path": str(path)}) + "\n")  # fmt: skip
    return path


def unread(root: Path) -> list[dict]:
    """The digests not yet marked read, newest last."""
    p = root / QUEUE_DIR / "UNREAD.jsonl"
    if not p.exists():
        return []
    items: dict[str, dict] = {}
    for line in p.read_text(encoding="utf-8").splitlines():
        e = json.loads(line)
        if e["event"] == "unread":
            items[e["id"]] = e
        else:
            items.pop(e["id"], None)
    return list(items.values())


def mark_read(root: Path, run_id: str) -> None:
    with open(root / QUEUE_DIR / "UNREAD.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"event": "read", "id": run_id, "ts": time.time()}) + "\n")


def queue_roots(root: Path) -> list[Path]:
    """Every result root under ``root`` that has a digest queue: ``root`` itself and its direct subdirectories (an A/B started with ``--results <root>/ab``
    or another directory publishes its digest next to its own store, so the queue of the default root alone showed nothing for such a run)."""
    out = [root] if (root / QUEUE_DIR / "UNREAD.jsonl").exists() else []
    if root.is_dir():
        out += [
            d
            for d in sorted(root.iterdir())
            if d.is_dir() and (d / QUEUE_DIR / "UNREAD.jsonl").exists()
        ]
    return out


def main(argv: list[str] | None = None) -> int:
    """``python -m yunshu_verify.digest unread | read RUN_ID | backfill``: list the queue, mark one read, or digest every stored run (all land unread)."""
    import argparse

    from .store import ResultStore

    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("cmd", choices=("unread", "read", "backfill"))
    ap.add_argument("run_id", nargs="?")
    ap.add_argument("--root")
    a = ap.parse_args(argv)
    st = ResultStore(a.root)
    # without --root: the default root and every queue under it
    roots = [st.root] if a.root else (queue_roots(st.root) or [st.root])
    if a.cmd == "unread":
        n = 0
        for r in roots:
            for e in unread(r):
                n += 1
                print(
                    f"[sev {e['severity']}] {e['id']}  {e['title']}\n    {e['path']}"
                    + (f"\n    queue: {r}" if r != st.root else "")
                )
        if not n:
            print(f"no unread digest (searched: {', '.join(str(r) for r in roots)})")
    elif a.cmd == "read" and a.run_id:
        for r in roots:
            if any(e["id"] == a.run_id for e in unread(r)):
                mark_read(r, a.run_id)
                break
        else:
            print(
                f"{a.run_id}: not in any unread queue (searched: {', '.join(str(r) for r in roots)})"
            )
            return 1
    elif a.cmd == "backfill":
        n = 0
        for (rid,) in st.db.execute(
            "SELECT run_id FROM ab_runs ORDER BY started"
        ).fetchall():
            d = build(st.db, rid)
            if (
                d and (d["findings"])
            ):  # a backfilled run with nothing to look at is not queued
                publish(st.root, d)
                n += 1
        print(json.dumps({"queued": n}))
    else:
        return 2
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
