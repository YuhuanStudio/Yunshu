"""SPEC-32 round 3: tables from the disk_hit_gap and shared_prefix_conc result files (CPU).

s32_tables.py gap   DIR            DIR holds gap-<arm>-<warm|cold>-<n>/res.json
s32_tables.py conc  DIR            DIR holds conc-<arm>-<ctx>-c<C>-r<round>/res.json
"""

from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path


def load(path: Path) -> dict | None:
    try:
        d = json.loads(path.read_text())
    except (OSError, ValueError):
        return None
    return d if d.get("complete") else None


def gap_rows(root: Path) -> list[tuple[str, str, int, float, float]]:
    """(arm, mode, round, A worst gap during B in ms, B TTFT in ms) of every complete result."""
    rows = []
    for f in sorted(root.glob("gap-*/res.json")):
        m = re.match(r"gap-(\w+)-(warm|cold)-(\d+)$", f.parent.name)
        d = load(f)
        if m and d:
            rows.append(
                (
                    m[1],
                    m[2],
                    int(m[3]),
                    float(d["row_a"]["gap_max_during_ms"]),
                    float(d["row_b"]["ttft_ms"]),
                )
            )
    return rows


def conc_rows(root: Path) -> list[dict]:
    rows = []
    for f in sorted(root.glob("conc-*/res.json")):
        m = re.match(r"conc-(\w+)-(\d+)-c(\d+)-r(\d+)$", f.parent.name)
        d = load(f)
        if not (m and d):
            continue
        per_row = [s["decode_tok_s"] for s in d["streams"] if s.get("decode_tok_s")]
        rows.append(
            dict(
                arm=m[1],
                ctx=int(m[2]),
                c=int(m[3]),
                rnd=int(m[4]),
                agg=d["wall_agg"],
                sum_dec=d["sum_dec"],
                per_row=statistics.median(per_row) if per_row else None,
                ttft_med=d["prompt_ms_median"],
                ttft_max=d["prompt_ms_max"],
                active=d["active_max_gib"],
                peak=d["after_cell"]["peak_gib"],
            )
        )
    return rows


def main(argv: list[str]) -> int:
    kind, root = argv[0], Path(argv[1])
    if kind == "gap":
        print("arm   mode  round   A worst gap ms   B TTFT ms")
        for arm, mode, n, gap, ttft in gap_rows(root):
            print(f"{arm:5} {mode:5} {n:5} {gap:16.0f} {ttft:11.0f}")
        return 0
    print(
        "arm   ctx    C rnd   agg tok/s  sum_dec  row tok/s  ttft med  ttft max  active GiB  peak GiB"
    )
    for r in sorted(
        conc_rows(root), key=lambda r: (r["ctx"], r["c"], r["rnd"], r["arm"])
    ):
        print(
            f"{r['arm']:5} {r['ctx']:6} {r['c']:2} {r['rnd']:3} {r['agg']:11.1f} {r['sum_dec']:8.1f} {r['per_row']:10.1f} {r['ttft_med']:9.0f} {r['ttft_max']:9.0f} {r['active']:11.1f} {r['peak']:9.1f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
