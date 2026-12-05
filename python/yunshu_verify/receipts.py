"""Generated receipts (M22): the MODEL_SUPPORT table and the version-to-version speed comparison, both read from the A/B verdicts of the
result store. Output only; nothing is written into the repository and nothing is committed (PERF_TREND stays an append-only log that people
paste measured, shipped changes into; the block of one run is in its ``verdict.md``).

    python -m yunshu_verify.receipts model-support [--results DIR]
    python -m yunshu_verify.receipts compare A B   [--results DIR] [--model ID]   (A, B: commit prefixes)
    python -m yunshu_verify.receipts family-support [--results DIR]                     (the table by architecture family, MS-142)
    python -m yunshu_verify.receipts accuracy      [--results DIR] [--model ID]   (arithmetic accuracy per investigation, MS-149)

A catalog model with no verdict is ``NOT_RUN`` in the table, never absent; a stage that never ran for a model is ``-``.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

from . import paths

DEFAULT_RESULTS = paths.RESULTS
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


_RANK = {"FAIL": 0, "INCONCLUSIVE": 1, "PASS": 2}


def family_support(vs: list[dict], catalog: list[dict]) -> str:
    """The per-family pass/fail table: one row per architecture family of the catalog, one column per stage that appears anywhere, each cell the WORST
    newest status among the family's models (FAIL < INCONCLUSIVE < PASS) with how many of them ran it; a family none of whose models has a verdict is
    ``NOT_RUN``. Tiny architecture checkpoints share their family with the real models they stand in for."""
    got = latest_by_stage(vs)
    fams: dict[str, list[str]] = {}
    for r in catalog:
        fams.setdefault(str(r.get("family") or "?"), []).append(r["id"])
    cols = sorted({s for m in got.values() for s in m})
    lines = [
        "| family | models | " + " | ".join(cols) + " |",
        "|---|---|" + "---|" * len(cols),
    ]
    for fam, ids in sorted(fams.items()):
        ran = [m for m in ids if m in got]
        if not ran:
            lines.append(
                f"| {fam} | {len(ids)} | " + " | ".join("NOT_RUN" for _ in cols) + " |"
            )
            continue
        cells = []
        for c in cols:
            sts = [got[m][c]["status"] for m in ran if c in got[m]]
            cells.append(
                "-"
                if not sts
                else f"{min(sts, key=lambda s: _RANK.get(s, 1))} ({len(sts)}/{len(ids)})"
            )
        lines.append(f"| {fam} | {len(ids)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


ACCURACY_STAGES = ("kld", "kld_ref", "kld_ref_decode")


def accuracy_rows(vs: list[dict], model: str | None = None) -> list[dict]:
    """One row per (investigation, stage): the arithmetic-accuracy numbers of an A/B run (its label is the investigation), not of a block. ``kld_ref`` /
    ``kld_ref_decode`` carry the fp32-reference numbers of ``base_vs_cand`` (mean / p99 KLD, top-1 agreement, perplexity delta); ``kld`` (base vs
    candidate on continuous text) the mean of the per-corpus means and the smallest top-1 agreement. A stage that did not run has no row."""
    rows = []
    for v in vs:
        if model and v.get("model") != model:
            continue
        for st in v.get("stages") or []:
            name, nums = st.get("name"), st.get("numbers") or {}
            if name not in ACCURACY_STAGES or st.get("status") in (None, "INFRA"):
                continue
            if name == "kld":
                sets = [
                    x
                    for x in (nums.get("continuous") or {}).values()
                    if isinstance(x, dict) and x.get("kld_mean") is not None
                ]
                if not sets:
                    continue
                num = {
                    "kld_mean": statistics.fmean(x["kld_mean"] for x in sets),
                    "kld_p99": None,
                    "top1": min(
                        x["top1_agree"] for x in sets if x.get("top1_agree") is not None
                    )
                    if any(x.get("top1_agree") is not None for x in sets)
                    else None,
                    "delta_ppl": None,
                }
            else:
                b = nums.get("base_vs_cand") or {}
                if b.get("kld_mean") is None:
                    continue
                num = {
                    "kld_mean": b["kld_mean"],
                    "kld_p99": b.get("kld_p99"),
                    "top1": b.get("top1"),
                    "delta_ppl": b.get("delta_ppl"),
                }
            rows.append(
                {
                    "investigation": v.get("label") or v.get("run_id"),
                    "model": v.get("model"),
                    "commit": _commit(v),
                    "stage": name,
                    "status": st.get("status"),
                    **num,
                }
            )
    return rows


def accuracy(vs: list[dict], model: str | None = None) -> str:
    """The accuracy table of ``accuracy_rows``: investigations side by side, newest last."""
    rows = accuracy_rows(vs, model)
    if not rows:
        return "no accuracy stage (kld / kld_ref / kld_ref_decode) in the store"

    def f(x, p=4):
        return "-" if x is None else f"{x:.{p}f}"

    lines = [
        "| investigation | model | commit | stage | status | KLD mean | KLD p99 | top-1 | dPPL |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {r['investigation']} | {r['model']} | {r['commit']} | {r['stage']} | {r['status']} | {f(r['kld_mean'])} | {f(r['kld_p99'], 3)} | {f(r['top1'], 3)} | {f(r['delta_ppl'], 2)} |"
        for r in rows
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="yunshu_verify.receipts")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("model-support")
    fs = sub.add_parser("family-support")
    ac = sub.add_parser("accuracy")
    ac.add_argument("--model")
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--model")
    for p in (s, c, ac, fs):
        p.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    a = ap.parse_args(argv)
    vs = verdicts(a.results)
    if a.cmd == "model-support":
        from .sources.models import load_catalog

        print(model_support(vs, [r["id"] for r in load_catalog()]))
    elif a.cmd == "family-support":
        from .sources.models import load_catalog

        print(family_support(vs, load_catalog()))
    elif a.cmd == "accuracy":
        print(accuracy(vs, a.model))
    else:
        print(compare(vs, a.a, a.b, a.model))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
