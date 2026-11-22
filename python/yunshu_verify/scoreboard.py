"""Measure the measurer (METHOD_CHANGES M24): how often an A/B run reaches a decisive verdict, what it costs, how small a speed
change it can see, and how often an A/A run raises a false alarm.

Reads ``<results>/ab/*/verdict.json`` (CPU only). ``python -m yunshu_verify.scoreboard [--since-days N] [--json]``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

DEFAULT_RESULTS = Path("/Volumes/P5Plus/yunshu-build/verify-results")
DECISIVE = ("PASS", "FAIL")


def load_runs(results: Path, since: float = 0.0) -> list[dict]:
    runs = []
    for f in sorted((results / "ab").glob("*/verdict.json")):
        try:
            v = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(v, dict) and float(v.get("started") or 0) >= since:
            runs.append(v)
    return runs


def is_aa(run: dict) -> bool:
    """An A/A run: labelled so (``aa``, ``aap`` paired-speed, ``-aa-``, ``-aa`` suffix) or the same commit and settings on both arms
    (a spec on/off pair of one commit differs by its stage, never by label, so a ``gspec`` stage run is not one)."""
    label = str(run.get("label", "")).lower()
    if label.startswith(("aa", "ab-aa")) or "-aa-" in label or label.endswith("-aa"):
        return True
    if "-aap" in label or label.startswith("verify2-aap"):
        return True
    b, c = run.get("base") or {}, run.get("cand") or {}
    same = bool(b.get("commit")) and b.get("commit") == c.get("commit")
    gspec = any(
        str(s.get("name", "")).startswith("gspec") for s in run.get("stages", [])
    )
    return same and run.get("base_env") == run.get("cand_env") and not gspec


def _norm(status: str | None) -> str:
    s = (status or "?").upper()
    return "INFRA" if s.startswith("INFRA") else s


def scoreboard(runs: list[dict]) -> dict:
    overall = Counter(_norm(r.get("overall")) for r in runs)
    n = len(runs)
    decisive = sum(overall[k] for k in DECISIVE)
    gpu_min = sum(float(r.get("gpu_minutes") or 0) for r in runs)
    stages: dict[str, Counter] = defaultdict(Counter)
    mde: dict[str, list[float]] = defaultdict(list)
    stage_min: dict[str, float] = defaultdict(float)
    for r in runs:
        for s in r.get("stages", []):
            stages[s.get("name", "?")][_norm(s.get("status"))] += 1
            stage_min[s.get("name", "?")] += float(s.get("gpu_s") or 0) / 60
            if s.get("name") == "speed":
                for c in (s.get("numbers") or {}).get("cells", []):
                    if isinstance(c.get("limit_pct"), (int, float)):
                        mde[c.get("metric", "?")].append(float(c["limit_pct"]))
    aa = [r for r in runs if is_aa(r)]
    aa_bad = [r for r in aa if _norm(r.get("overall")) in ("FAIL", "INCONCLUSIVE")]
    return {
        "runs": n,
        "overall": dict(overall),
        "decisive_rate": decisive / n if n else None,
        "infra_rate": overall["INFRA"] / n if n else None,
        "gpu_min_total": round(gpu_min, 1),
        "gpu_min_per_decisive": round(gpu_min / decisive, 2) if decisive else None,
        "stages": {k: dict(v) for k, v in sorted(stages.items())},
        "stage_gpu_min": {k: round(v, 1) for k, v in sorted(stage_min.items()) if v},
        "speed_mde_pct_median": {
            k: round(statistics.median(v), 2) for k, v in sorted(mde.items())
        },
        "aa_runs": len(aa),
        "aa_false_alarm_rate": len(aa_bad) / len(aa) if aa else None,
        "aa_fail_runs": sum(_norm(r.get("overall")) == "FAIL" for r in aa),
        "aa_by_stage": dict(
            Counter(
                f"{s.get('name', '?')}:{_norm(s.get('status'))}"
                for r in aa_bad
                for s in r.get("stages", [])
                if _norm(s.get("status")) in ("FAIL", "INCONCLUSIVE")
            )
        ),
    }


def cell_mde_history(
    runs: list[dict], model: str | None = None
) -> dict[str, list[float]]:
    """metric -> the MDE (half-width of its interval, percent) each recorded paired-speed cell stopped with, newest last."""
    out: dict[str, list[float]] = defaultdict(list)
    for r in sorted(runs, key=lambda r: float(r.get("started") or 0)):
        if model and r.get("model") != model:
            continue
        for s in r.get("stages", []):
            if s.get("name") in ("speed", "speed_long"):
                for c in (s.get("numbers") or {}).get("pairs", []) or []:
                    if isinstance(c.get("mde_pct"), (int, float)) and c.get("n_pairs"):
                        out[c["metric"]].append(float(c["mde_pct"]))
            if (
                s.get("name") in LONG_STAGES
            ):  # the round cells: their noise (same-arm round spread) is the MDE analog
                for c in (s.get("numbers") or {}).get("cells", []) or []:
                    if isinstance(c.get("noise_pct"), (int, float)) and c.get("metric"):
                        out[f"{s['name']}:{c['metric']}"].append(float(c["noise_pct"]))
    return out


LONG_STAGES = ("speed_long", "speed_ttft_long")


def undecidable_long_stage(
    hist: dict[str, list[float]], stage: str, tol_pct: float, min_runs: int = 3
) -> dict[str, float]:
    """M30 for a round-based long stage: ``{metric: median noise}`` when EVERY metric recorded for the stage has at least ``min_runs``
    records and a median noise above the tolerance (the stage cannot decide anything), else empty (a stage with one decidable metric runs)."""
    pre = f"{stage}:"
    mets = {k: v for k, v in hist.items() if k.startswith(pre)}
    if not mets or any(len(v) < min_runs for v in mets.values()):
        return {}
    med = {k[len(pre) :]: round(statistics.median(v), 2) for k, v in mets.items()}
    return med if all(m > tol_pct for m in med.values()) else {}


def underpowered(
    hist: dict[str, list[float]], metrics: list[str], tol_pct: float, min_runs: int = 3
) -> dict[str, float]:
    """M30 at submit: the cells whose median recorded MDE is above the tolerance (at least ``min_runs`` records): the protocol cannot decide them."""
    return {
        m: round(statistics.median(hist[m]), 2)
        for m in metrics
        if len(hist.get(m, ())) >= min_runs and statistics.median(hist[m]) > tol_pct
    }


def render(sb: dict) -> str:
    pct = lambda x: "n/a" if x is None else f"{100 * x:.0f}%"  # noqa: E731
    o = sb["overall"]
    lines = [
        f"A/B runs {sb['runs']}: " + " ".join(f"{k} {v}" for k, v in sorted(o.items())),
        f"decisive (PASS+FAIL) {pct(sb['decisive_rate'])}, INFRA {pct(sb['infra_rate'])}, "
        f"GPU-min per decisive verdict {sb['gpu_min_per_decisive']} (total {sb['gpu_min_total']} min)",
        f"A/A false alarms {pct(sb['aa_false_alarm_rate'])} of {sb['aa_runs']} A/A runs (FAIL {sb['aa_fail_runs']}; by stage {sb['aa_by_stage']})",
    ]
    if sb["stage_gpu_min"]:
        lines.append(
            "GPU-min by stage (runs since stage minutes were recorded): "
            + ", ".join(f"{k} {v}" for k, v in sb["stage_gpu_min"].items())
        )
    sp = sb["stages"].get("speed")
    if sp:
        lines.append(
            "speed cells: " + " ".join(f"{k} {v}" for k, v in sorted(sp.items()))
        )
    if sb["speed_mde_pct_median"]:
        lines.append(
            "speed MDE (median limit %): "
            + ", ".join(f"{k} {v}" for k, v in sb["speed_mde_pct_median"].items())
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    ap.add_argument("--since-days", type=float, default=0.0)
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    since = time.time() - a.since_days * 86400 if a.since_days else 0.0
    sb = scoreboard(load_runs(a.results, since))
    print(json.dumps(sb, indent=1) if a.json else render(sb))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
