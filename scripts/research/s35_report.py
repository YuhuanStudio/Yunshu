"""SPEC-35: turn the window results (rsi/results/s35/*.jsonl) into the report tables (sections 2 and 3).

usage: python s35_report.py RESULTS_DIR > tables.md
Cells: one row per (cell, conc) and arm: kept % of the main LLM, worst decode gap, aux p50 / p95, fidelity, peak memory of the
arm, as "r1 / r2" so the round spread is visible. A failed or unsupported cell prints its error, never a blank.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ARMS = ["yunshu", "yunshu_ane", "omlx", "separate"]


def load(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def pair(vals: list, fmt: str) -> str:
    return (
        " / ".join("-" if v is None else format(v, fmt) for v in vals) if vals else "-"
    )


def fid_text(f: dict | None) -> str:
    if not f:
        return ""
    return ", ".join(
        f"{k} {v}" for k, v in f.items() if not isinstance(v, (dict, list))
    )


def cells_table(res: Path) -> str:
    rows: dict[tuple[str, int], dict[str, dict[int, dict]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    errors: dict[tuple[str, str], str] = {}
    for arm in ARMS:
        for rnd in (1, 2):
            f = res / f"{arm}-r{rnd}.jsonl"
            if not f.exists():
                continue
            for r in load(f):
                if "cell" not in r:
                    continue
                kind = r["cell"].split(":")[1] if ":" in r["cell"] else r["cell"]
                if r.get("ok"):
                    rows[(kind, r.get("conc", 0))][arm][rnd] = r
                else:
                    errors[(arm, kind)] = (r.get("error") or "")[:160]
    out = [
        "| cell | conc | arm | LLM kept % (r1 / r2) | worst decode gap ms | aux p50 s | aux p95 s | fidelity (r1) | arm peak GB |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for (kind, conc), by_arm in sorted(rows.items()):
        for arm in ARMS:
            rs = by_arm.get(arm)
            if not rs:
                continue
            g = lambda key, nd=None: [  # noqa: E731
                (rs[k].get(key) if k in rs else None) for k in (1, 2)
            ]
            kept = [None if v is None else v * 100 for v in g("llm_kept")]
            out.append(
                f"| {kind} | {conc} | {arm} | {pair(kept, '.1f')} | {pair(g('max_gap_during_ms'), '.0f')} "
                f"| {pair(g('aux_p50_s'), '.3f')} | {pair(g('aux_p95_s'), '.3f')} "
                f"| {fid_text((rs.get(1) or rs.get(2) or {}).get('fidelity'))} | {pair(g('mem_peak_gb'), '.1f')} |"
            )
    if errors:
        out += ["", "Cells that did not run (arm, cell: error):"]
        out += [f"- {a}, {k}: {e}" for (a, k), e in sorted(errors.items())]
    return "\n".join(out)


def turns_table(res: Path) -> str:
    out = [
        "| mode | turn | conc | arm | ok | wall s | steps (s) | LLM kept % | worst gap ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for f in sorted(res.glob("*-turns*.jsonl")):
        for r in load(f):
            if "turn" not in r:
                continue
            label = r.get("label", f.stem)
            arm = label.rsplit("-r", 1)[0]
            steps = ", ".join(f"{s['step']} {s['s']}" for s in r.get("steps", []))
            kept = r.get("llm_kept")
            out.append(
                f"| {r.get('mode', 'sdk')} | {r['turn']} | {r.get('conc')} | {arm} r{r.get('rep', '?')} "
                f"| {r.get('ok')} | {r.get('wall_s')} | {steps or str(r.get('error'))[:60]} "
                f"| {'-' if kept is None else round(kept * 100, 1)} | {r.get('worst_gap_ms', '-')} |"
            )
    return "\n".join(out)


def main() -> int:
    res = Path(sys.argv[1])
    print("## 2. Three-arm table per cell\n")
    print(cells_table(res))
    print("\n## 3. The two turns\n")
    print(turns_table(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
