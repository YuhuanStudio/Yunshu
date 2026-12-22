"""Row 5 profile: what share of a packed verify round is the GDN prework of the rows after the first?

Two measurements. Served: c4 and c8 on a Qwen3.5-family model; for every packed verify of two or more rows the row
widths and the wall time of the verify forward (the smallest denominator, so the share is not understated by drafting).
Then, per width tuple, a chain over all GDN layers of the same prework kernel: one launch per row (today), the first row
alone, and one launch over the concatenated rows (step A). ``extra`` = today minus the first row alone.

Decided before the run: step A is DROPPED if sum(extra) / sum(verify time) is under 3% at both c4 and c8.

    PYTHONPATH=python python scripts/research/gdn_rows_profile.py MODEL OUT.json   (through gpuq)
"""

from __future__ import annotations

import asyncio
import collections
import json
import statistics
import sys
import time
from pathlib import Path

MIN_SHARE = 0.03
TUPLES = 60  # distinct width tuples measured (the most frequent first)


def summarise(rounds: list[tuple[tuple[int, ...], float]], costs: dict) -> dict:
    """``rounds``: (row widths, verify ms). ``costs[widths]``: (today ms, first row ms, one launch ms)."""
    seen = [(w, ms) for w, ms in rounds if w in costs]
    total = sum(ms for _, ms in seen)
    extra = sum(costs[w][0] - costs[w][1] for w, _ in seen)
    saving = sum(costs[w][0] - costs[w][2] for w, _ in seen)
    return {
        "packed_rounds": len(rounds),
        "measured_rounds": len(seen),
        "rows_per_round": statistics.mean([len(w) for w, _ in rounds]) if rounds else 0,
        "verify_ms_median": statistics.median([ms for _, ms in rounds])
        if rounds
        else 0,
        "extra_rows_share": extra / total if total else 0.0,
        "step_a_saving_share": saving / total if total else 0.0,
    }


def verdict(cells: dict) -> str:
    if any(not c["measured_rounds"] for c in cells.values()):
        return "no-data"
    best = max(c["extra_rows_share"] for c in cells.values())
    return "open" if best >= MIN_SHARE else "refuted"


def prework_costs(shape: dict, tuples: list[tuple[int, ...]], reps: int = 7) -> dict:
    """Median ms of the three launch plans over ``shape["layers"]`` chained GDN layers, per width tuple."""
    import mlx.core as mx

    from yunshu_engine.kernels.omlx import gdn_prework as gp

    hk, hv, dk, dv = (shape[k] for k in ("hk", "hv", "dk", "dv"))
    c_dim = 2 * hk * dk + hv * dv
    conv = mx.random.normal((c_dim, 4, 1)).astype(mx.bfloat16)
    inv = dk**-0.5
    q_scale = mx.array(inv * inv, dtype=mx.bfloat16)
    k_scale = mx.array(inv, dtype=mx.bfloat16)

    def chain(rows: list[tuple[mx.array, mx.array]]) -> float:
        t0 = time.perf_counter()
        for _ in range(shape["layers"]):
            outs = [
                gp.gdn_prework_fused(m, w, conv, q_scale, k_scale, hk, hv, dk, dv)[:3]
                for m, w in rows
            ]
            mx.eval(outs)  # the next layer depends on this one
        return (time.perf_counter() - t0) * 1000

    out = {}
    for widths in tuples:
        rows = [
            (
                mx.random.normal((w, 1, c_dim)).astype(mx.bfloat16),
                mx.random.normal((w, 3, c_dim)).astype(mx.bfloat16),
            )
            for w in widths
        ]
        joined = [
            (
                mx.concatenate([m for m, _ in rows]),
                mx.concatenate([w for _, w in rows]),
            )
        ]
        mx.eval(rows, joined)
        plans = (rows, rows[:1], joined)
        chain(rows)  # compile
        chain(joined)
        times = [[chain(p) for p in plans] for _ in range(reps)]
        out[widths] = tuple(statistics.median(t) for t in zip(*times, strict=True))
    return out


async def run(model: str, out: Path) -> None:
    sys.path.insert(0, str(Path(__file__).parent))
    import mlx.core as mx
    from omlx_gap_bench import CODE, MATH, PROSE

    from yunshu_engine.arch.qwen35 import dflash
    from yunshu_engine.engine import Engine

    rounds: list[tuple[tuple[int, ...], float]] = []
    forward = dflash.forward

    def timed(lm, windows, *a, **kw):
        if len(windows) < 2:
            return forward(lm, windows, *a, **kw)
        t0 = time.perf_counter()
        results = forward(lm, windows, *a, **kw)
        mx.eval([r.hidden for r in results])
        widths = tuple(sorted(int(w.shape.width) for w in windows))
        rounds.append((widths, (time.perf_counter() - t0) * 1000))
        return results

    dflash.forward = timed
    engine = Engine(model)
    await engine.start()
    per_cell: dict[str, list] = {}
    try:
        layers = engine._model.language_model.model.layers
        gdn = [layer.linear_attn for layer in layers if layer.is_linear]
        shape = {
            "layers": len(gdn),
            "hk": gdn[0].num_k_heads,
            "hv": gdn[0].num_v_heads,
            "dk": gdn[0].head_k_dim,
            "dv": gdn[0].head_v_dim,
        }
        prompts = [PROSE, CODE, MATH, PROSE, CODE, MATH, PROSE, CODE]
        for name, n in (("c4", 4), ("c8", 8)):
            start = len(rounds)
            await asyncio.gather(
                *(
                    engine.generate(
                        messages=[{"role": "user", "content": p}],
                        max_tokens=384,
                        temperature=0.0,
                        enable_thinking=False,
                    )
                    for p in prompts[:n]
                )
            )
            per_cell[name] = rounds[start:]
            print(name, "packed rounds", len(per_cell[name]), flush=True)
            if not per_cell[name]:
                raise SystemExit(f"profile: no packed verify at {name}")
    finally:
        await engine.stop()
    common = collections.Counter(w for w, _ in rounds).most_common(TUPLES)
    costs = prework_costs(shape, [w for w, _ in common])
    cells = {name: summarise(r, costs) for name, r in per_cell.items()}
    result = {"gdn": shape, "cells": cells, "verdict": verdict(cells)}
    out.write_text(json.dumps(result))
    print("RESULT", json.dumps(result), flush=True)


if __name__ == "__main__":
    asyncio.run(run(sys.argv[1], Path(sys.argv[2])))
