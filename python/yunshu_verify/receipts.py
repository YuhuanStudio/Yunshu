"""Generated receipts (M22): the MODEL_SUPPORT table and the version-to-version speed comparison, both read from the A/B verdicts of the
result store. Output only; nothing is written into the repository and nothing is committed (PERF_TREND stays an append-only log that people
paste measured, shipped changes into; the block of one run is in its ``verdict.md``).

    python -m yunshu_verify.receipts model-support [--results DIR]
    python -m yunshu_verify.receipts compare A B   [--results DIR] [--model ID]   (A, B: commit prefixes)

A catalog model with no verdict is ``NOT_RUN`` in the table, never absent; a stage that never ran for a model is ``-``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

DEFAULT_RESULTS = Path("/Volumes/P5Plus/yunshu-build/verify-results")
GOOD = ("PASS",)


def verdicts(results: Path) -> list[dict]:
    """Every readable A/B verdict of the store, oldest first. A run without a verdict (killed, infra error with no stages) is skipped."""
    out = []
    for f in sorted((results / "ab").glob("*/verdict.json")):
        try:
            v = json.loads(f.read_text())
        except (OSError, ValueError):
            continue
        if isinstance(v, dict) and v.get("model") and v.get("stages") is not None:
            out.append(v)
    out.sort(key=lambda v: float(v.get("started") or 0))
    return out


def _commit(v: dict, arm: str = "cand") -> str:
    return str((v.get(arm) or {}).get("commit") or "")[:9]


def latest_by_stage(vs: list[dict]) -> dict[str, dict[str, dict]]:
    """model -> stage -> the newest stage result (status, commit, run, started). An INFRA_ERROR run never replaces a real result."""
    out: dict[str, dict[str, dict]] = {}
    for v in vs:  # oldest first, so the last write is the newest
        for st in v.get("stages") or []:
            if st.get("status") in (None, "INFRA"):
                continue
            out.setdefault(v["model"], {})[st["name"]] = {
                "status": st["status"],
                "commit": _commit(v),
                "run": v.get("run_id"),
                "started": float(v.get("started") or 0),
            }
    return out


def model_support(
    vs: list[dict], catalog_ids: list[str], stages: list[str] | None = None
) -> str:
    """A markdown table, one row per catalog model (plus any model with a verdict), one column per stage that appears anywhere."""
    got = latest_by_stage(vs)
    cols = stages or sorted({s for m in got.values() for s in m})
    models = list(dict.fromkeys([*catalog_ids, *sorted(set(got) - set(catalog_ids))]))
    lines = [
        "| model | " + " | ".join(cols) + " | newest |",
        "|---|" + "---|" * (len(cols) + 1),
    ]
    for m in models:
        row = got.get(m)
        if not row:
            lines.append(f"| {m} | " + " | ".join("NOT_RUN" for _ in cols) + " | - |")
            continue
        cells = [
            f"{row[c]['status']} @{row[c]['commit']}" if c in row else "-" for c in cols
        ]
        newest = max(r["started"] for r in row.values())
        lines.append(
            f"| {m} | "
            + " | ".join(cells)
            + f" | {time.strftime('%Y-%m-%d', time.gmtime(newest))} |"
        )
    return "\n".join(lines)


def speed_by_commit(vs: list[dict], model: str | None = None) -> dict:
    """(model, metric, unit) -> commit prefix -> values: the median of every paired speed cell that ran on that commit (either arm)."""
    out: dict[tuple, dict[str, list[float]]] = {}
    for v in vs:
        if model and v["model"] != model:
            continue
        for st in v.get("stages") or []:
            if st.get("name") not in ("speed", "speed_long"):
                continue
            for c in (st.get("numbers") or {}).get("pairs", []) or []:
                for arm, key in (("base", "base_median"), ("cand", "cand_median")):
                    val = c.get(key)
                    if isinstance(val, (int, float)):
                        k = (v["model"], c.get("metric"), c.get("unit"))
                        out.setdefault(k, {}).setdefault(_commit(v, arm), []).append(
                            float(val)
                        )
    return out


def compare(vs: list[dict], a: str, b: str, model: str | None = None) -> str:
    """Median value of each speed metric at commit ``a`` and ``b`` (prefixes) with the change; a tok/s metric is better when higher, a time
    when lower. A metric measured at only one of them is listed with ``-``: never a silent gap."""
    pa, pb = a[:9], b[:9]
    lines = [
        f"| model | metric | {pa} | {pb} | change | better? |",
        "|---|---|---|---|---|---|",
    ]
    for (m, metric, unit), by in sorted(
        speed_by_commit(vs, model).items(), key=lambda kv: tuple(map(str, kv[0]))
    ):
        va, vb = by.get(pa), by.get(pb)
        if not va and not vb:
            continue
        ma = statistics.median(va) if va else None
        mb = statistics.median(vb) if vb else None
        if ma is None or mb is None or ma == 0:
            lines.append(
                f"| {m} | {metric} | {'-' if ma is None else format(ma, 'g')} | {'-' if mb is None else format(mb, 'g')} | - | - |"
            )
            continue
        pct = (mb / ma - 1.0) * 100.0
        verdict = (
            "same" if pct == 0 else ("yes" if (pct > 0) == (unit == "tok/s") else "no")
        )
        lines.append(f"| {m} | {metric} | {ma:g} | {mb:g} | {pct:+.1f}% | {verdict} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yunshu_verify.receipts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("model-support")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--model")
    for p in (s, c):
        p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    a = ap.parse_args(argv)
    vs = verdicts(a.results)
    if a.cmd == "model-support":
        from .sources.models import load_catalog

        print(model_support(vs, [r["id"] for r in load_catalog()]))
    else:
        print(compare(vs, a.a, a.b, a.model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
