"""Upper bound of what loading each routed expert once could save in a verify forward.

Time the Flash-Next routed-expert kernels (gate/up then down, one threadgroup per (row, slot) pair) at Qwen4-35B-A3B's real shapes
(256 experts, hidden 2048, expert width 512, top-8, 4-bit group 32) on random weights, for R rows whose picks are
(a) all the same eight experts, (b) drawn from a pool of ``--pool`` experts (the overlap the served 4-row verify shows),
(c) all distinct (up to 256). Weights of ``--layers`` layers cycle so the cache cannot hold them. The gap (c) - (a) is the cost of
expert traffic a one-load-per-expert kernel could remove; (b) is where the served overlap sits. A timing run: submit through gpuq.

    moe_dedup_bound.py --rows 4,8,16 --pool 50 --layers 6 --reps 30 --out OUT.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

E, D, H, K = 256, 2048, 512, 8


def build_picks(
    rows: int, experts: int, top_k: int, pool: int, seed: int
) -> np.ndarray:
    """[rows, top_k] expert ids, each row's ids distinct, all ids drawn from ``pool`` experts (pool >= top_k)."""
    rng = np.random.RandomState(seed)
    ids = rng.permutation(experts)[:pool]
    return np.stack([rng.permutation(ids)[:top_k] for _ in range(rows)])


def logits_for(picks: np.ndarray, experts: int) -> np.ndarray:
    """Router logits whose top-k per row are exactly ``picks`` (descending along the row's own order)."""
    out = np.full((picks.shape[0], experts), -10.0, dtype=np.float32)
    for r, row in enumerate(picks):
        for rank, e in enumerate(row):
            out[r, e] = 10.0 - rank
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="4,8,16")
    ap.add_argument("--pool", type=int, default=50)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    here = Path(__file__).resolve()
    sys.path.insert(0, str(here.parents[2] / "python"))
    import mlx.core as mx
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchGLU

    from yunshu_engine.arch.qwen4.kernels.tf_flash_next import experts as ex

    class Lin:
        def __init__(self, m):
            self.weight, self.scales, self.biases = (
                m.weight[0],
                m.scales[0],
                m.biases[0],
            )
            self.bits, self.group_size = m.bits, m.group_size

    mx.random.seed(0)
    layers = []
    for _ in range(a.layers):
        sw = SwitchGLU(D, H, E)
        sw.set_dtype(mx.bfloat16)
        nn.quantize(sw, group_size=32, bits=4)
        se = SwitchGLU(D, H, 1)
        se.set_dtype(mx.bfloat16)
        nn.quantize(se, group_size=32, bits=4)
        mx.eval(sw.parameters(), se.parameters())
        layers.append((sw, (Lin(se.gate_proj), Lin(se.up_proj)), Lin(se.down_proj)))
    result: dict = {"pool": a.pool, "cases": {}}
    for rows in (int(r) for r in a.rows.split(",")):
        x = mx.random.normal((rows, D)).astype(mx.bfloat16)
        for name, pool in (("same", K), ("pool", a.pool), ("distinct", E)):
            picks = build_picks(rows, E, K, min(pool, E), rows)
            logits = mx.array(logits_for(picks, E))
            uniq = int(np.unique(picks).size)
            times = []
            for rep in range(a.reps + 3):
                t0 = time.perf_counter()
                for sw, shared, sdown in layers:
                    act, pk, _w = ex.expert_gateup(
                        x, logits, K, E, sw.gate_proj, sw.up_proj, shared=shared
                    )
                    y = ex.expert_down_y(act, pk, sw.down_proj, sdown)
                    mx.eval(y)
                if rep >= 3:
                    times.append((time.perf_counter() - t0) / a.layers * 1000)
            times.sort()
            result["cases"][f"R{rows}-{name}"] = {
                "unique_experts": uniq,
                "ms_per_layer_median": round(times[len(times) // 2], 4),
                "ms_per_layer_min": round(times[0], 4),
            }
            print(
                f"R={rows} {name} unique={uniq}",
                result["cases"][f"R{rows}-{name}"],
                flush=True,
            )
    Path(a.out).write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
