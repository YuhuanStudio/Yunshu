"""Measure the measurer (METHOD_CHANGES M24): how often an A/B run reaches a decisive verdict, what it costs, how small a speed
change it can see, and how often an A/A run raises a false alarm.

Reads ``<results>/ab/*/verdict.json`` (CPU only). ``python -m yunshu_verify.scoreboard [--since-days N] [--json]``.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from . import paths

DEFAULT_RESULTS = paths.RESULTS
DECISIVE = ("PASS", "FAIL")
# a run that measured and answered; INFRA / CANCELLED / NOT_RUN runs never ran a comparison
VERDICTS = ("PASS", "FAIL", "INCONCLUSIVE")


class Target:
    """Numeric targets the scoreboard is judged against (2026-11-28: none were written down)."""

    aa_fail_rate = 0.05  # an A/A run is a FAIL by chance only: the tests' alpha
    # FAIL + INCONCLUSIVE of the A/A runs that reached a verdict
    aa_not_green_rate = 0.15
    # median decode_tps limit_pct (the CI half width the protocol can resolve), 27B / Flash-Next
    decode_mde_pct = 2.0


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


DIAGNOSTIC_SUITES = frozenset({"round_profile"})


def is_aa(run: dict) -> bool:
    """An A/A run: labelled so (``aa``, ``aap`` paired-speed, ``-aa-``, ``-aa`` suffix) or the same commit and settings on both arms
    (a spec on/off pair of one commit differs by its stage, never by label, so a ``gspec`` stage run is not one)."""
    # candidate-only diagnostics carry the same tree on both sides by construction; they compare nothing
    if run.get("suite") in DIAGNOSTIC_SUITES:
        return False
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


def _overall(run: dict) -> str:
    """A run's verdict class. Before the CANCELLED verdict an operator cancel was stored as INFRA_ERROR with the cancel in its cause."""
    o = _norm(run.get("overall"))
    if o == "INFRA" and "cancelled by the operator" in str(
        run.get("infra_error") or ""
    ):
        return "CANCELLED"
    return o


def scoreboard(runs: list[dict]) -> dict:
    overall = Counter(_overall(r) for r in runs)
    # the operator's answer: neither a verdict nor an infrastructure failure
    cancelled = overall.pop("CANCELLED", 0)
    n = len(runs) - cancelled
    runs = [r for r in runs if _overall(r) != "CANCELLED"]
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
    aa_all = [r for r in runs if is_aa(r)]
    # the rate is over A/A runs that reached a verdict: a run refused at submit (duplicate label) or ended INFRA measured nothing and
    # used to dilute it (2026-11-28: 29% of 77 'runs', 24 of which never ran; 60% not green over the 62 that did)
    aa = [r for r in aa_all if _overall(r) in VERDICTS]
    aa_bad = [r for r in aa if _norm(r.get("overall")) in ("FAIL", "INCONCLUSIVE")]
    return {
        "runs": n,
        "cancelled": cancelled,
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
        "aa_never_ran": len(aa_all) - len(aa),
        "aa_false_alarm_rate": len(aa_bad) / len(aa) if aa else None,
        "aa_fail_rate": sum(_norm(r.get("overall")) == "FAIL" for r in aa) / len(aa)
        if aa
        else None,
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
    from .pairedspeed import DECODE_PAIRS_ALT, PREFIX_MAX_PAIRS, WARM_FLOOR_MS

    out: dict[str, list[float]] = defaultdict(list)
    for r in sorted(runs, key=lambda r: float(r.get("started") or 0)):
        if model and r.get("model") != model:
            continue
        for s in r.get("stages", []):
            if s.get("name") in ("speed", "speed_long"):
                resident = (s.get("numbers") or {}).get("resident", True)
                for c in (s.get("numbers") or {}).get("pairs", []) or []:
                    if isinstance(c.get("mde_pct"), (int, float)) and c.get("n_pairs"):
                        base_ms = c.get("base_median")
                        # a warm TTFT whose interval is under the warm floor in ms is decided ok by the floor: not underpowered (27B ttft_warm@1k: +-3% of 13 ms)
                        if (
                            str(c["metric"]).startswith("ttft_warm")
                            and isinstance(base_ms, (int, float))
                            and c["mde_pct"] / 100.0 * base_ms < WARM_FLOOR_MS
                        ):
                            continue
                        if str(c.get("stopped", "")).startswith("drift"):
                            # a void cell's interval says nothing about what the protocol can resolve
                            continue
                        mde = float(c["mde_pct"])
                        cap = (
                            PREFIX_MAX_PAIRS
                            if str(c["metric"]).startswith("ttft_prefix")
                            else (
                                DECODE_PAIRS_ALT
                                if str(c["metric"]).startswith("decode:")
                                and not resident
                                else 0
                            )
                        )
                        old_cap = re.match(r"pair cap (\d+)", str(c.get("stopped", "")))
                        if old_cap and cap > int(old_cap.group(1)):
                            # it ended at a pair cap that is higher now: the interval narrows with sqrt(samples)
                            mde *= (int(old_cap.group(1)) / cap) ** 0.5
                        out[c["metric"]].append(mde)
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
        f"A/A not green {pct(sb['aa_false_alarm_rate'])} (target <= {pct(Target.aa_not_green_rate)}), FAIL {pct(sb['aa_fail_rate'])} "
        f"(target <= {pct(Target.aa_fail_rate)}) of {sb['aa_runs']} A/A runs with a verdict ({sb['aa_never_ran']} never ran: excluded; "
        f"by stage {sb['aa_by_stage']})",
    ]
    if sb.get("cancelled"):
        lines.append(f"{sb['cancelled']} operator-cancelled run(s) excluded")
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
            + f" (target: decode_tps <= {Target.decode_mde_pct})"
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
