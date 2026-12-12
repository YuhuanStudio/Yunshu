#!/usr/bin/env python3
"""SPEC-20 measurement: bare decomposition of the bins-only pipeline at a given depth.

Per kernel (score -> bins, select -> prov/cand/count/tstate, refine -> final bits, expand -> picks)
plus the production wall (full zen_select at the default budget), at 2048 rows. The validated
protocol: production-shaped 3-D keys, 0.3 s matmul burn-in, clear_cache, warmup 2, median of 7 with
min/max, and the in-run picks contract (the manual pipeline's picks must be bitwise-equal to
zen_select's, and row 0's must be the numpy top-512 of the score kernel's values -- the check that
caught the 2-D-keys empty-launch artifact in SPEC-18/19).

The "before" numbers are the row19 runs on the clean main snapshot (old pipeline):
450K wall 15.940 ms (score 6.833 / select 7.648 / expand 0.417), 128K wall 3.898 ms
(score 2.143 / select 1.864 / expand 0.232).

    gpuq submit --label s20-decomp --mem-gb 8 --priority 0 --quiet \
        --out results/row20-decomp-450k.json --out results/row20-decomp-128k.json -- \
        bash -c "python scripts/research/row20_decomp.py --blocks 115200 --out results/row20-decomp-450k.json \
                 && python scripts/research/row20_decomp.py --blocks 32768 --out results/row20-decomp-128k.json"
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

ROWS = 2048
TOP_K = 512
REPS = 7
WARMUP = 2


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True)
    parser.add_argument("--blocks", type=int, default=115200)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    from yunshu_engine.arch.qwen4.kernels import qsa_zen_select as qzs

    rows, blocks = ROWS, args.blocks
    if args.dry_run:
        assert "BINS" in qzs._SELECT_SOURCE and "BINS" in qzs._SCORE_SOURCE, (
            "not the SPEC-20 tree"
        )
        print(f"dry-run OK: SPEC-20 pipeline; shape {rows} x {blocks}")
        return 0

    import mlx.core as mx
    import numpy as np

    rng = np.random.default_rng(7)
    q4 = mx.array(rng.standard_normal((1, 4, rows, 128)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k3 = mx.array(rng.standard_normal((1, 1, blocks, 128)).astype(np.float32)).astype(
        mx.bfloat16
    )
    comp_np = np.full((1, rows), blocks, dtype=np.int32)
    comp1 = mx.array(comp_np)
    comp = mx.full((rows,), blocks, mx.int32)
    div = qzs._divisor(float(np.sqrt(128.0)))
    q2 = mx.contiguous(q4.transpose(0, 2, 1, 3)).reshape(rows, 4, 128)
    q_pad = mx.concatenate([q2.reshape(rows, 512), mx.zeros((4, 512), dtype=q2.dtype)])
    keys = mx.contiguous(k3.reshape(1, blocks, 128))

    mask_words = (blocks + 31) // 32
    block_tiles = (blocks + qzs.SCORE_BLOCKS - 1) // qzs.SCORE_BLOCKS
    row_tiles = rows // qzs.PREFILL_ROWS
    steps = min(
        qzs.MAX_STEPS, max(1, -(-row_tiles * block_tiles // qzs.MIN_SCORE_GROUPS))
    )
    off = mx.array([0, rows, 0, steps, mask_words], dtype=mx.int32)

    # burn-in: ramp the clocks before any timed call
    burn = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
    t_end = time.perf_counter() + 0.3
    while time.perf_counter() < t_end:
        out = burn @ burn * 0.01
        mx.eval(out)
        burn = out
    mx.clear_cache()

    def timed(fn):
        for _ in range(WARMUP):
            mx.eval(fn())
        walls = []
        last = None
        for _ in range(REPS):
            t0 = time.perf_counter()
            last = fn()
            mx.eval(last)
            walls.append((time.perf_counter() - t0) * 1e3)
        return {
            "ms_median": round(statistics.median(walls), 3),
            "ms_min": round(min(walls), 3),
            "ms_max": round(max(walls), 3),
        }, last

    score_grid = (
        -(-block_tiles // steps) * qzs.SCORE_THREADS,
        row_tiles * qzs.SCORE_THREADS,
        1,
    )
    row_grid = (rows * qzs.SELECT_THREADS, 1, 1)

    def score_fn():
        return qzs._kernel("score", TOP_K)(
            inputs=[q2, keys, comp, div, off],
            grid=score_grid,
            threadgroup=(qzs.SCORE_THREADS, 1, 1),
            output_shapes=[(rows, blocks)],
            output_dtypes=[mx.uint16],
        )[0]

    score_stats, bins = timed(score_fn)

    def select_fn():
        return qzs._kernel("select", TOP_K)(
            inputs=[bins, comp, off],
            grid=row_grid,
            threadgroup=(qzs.SELECT_THREADS, 1, 1),
            output_shapes=[
                (rows, mask_words),
                (rows, qzs.ZEN_MAX_CAND),
                (rows,),
                (rows * 3,),
            ],
            output_dtypes=[mx.uint32, mx.int32, mx.int32, mx.int32],
        )

    select_stats, sel_out = timed(select_fn)
    prov, cand, count, tstate = sel_out

    def refine_fn():
        return qzs._kernel("refine", TOP_K)(
            inputs=[cand, count, tstate, prov, q_pad, keys, div, comp, off],
            grid=row_grid,
            threadgroup=(qzs.SELECT_THREADS, 1, 1),
            output_shapes=[(rows, mask_words)],
            output_dtypes=[mx.uint32],
        )[0]

    refine_stats, final_bits = timed(refine_fn)

    def expand_fn():
        return qzs._kernel("expand", TOP_K)(
            inputs=[final_bits, comp, off],
            grid=row_grid,
            threadgroup=(qzs.SELECT_THREADS, 1, 1),
            output_shapes=[(rows * TOP_K,)],
            output_dtypes=[mx.int32],
        )[0]

    expand_stats, picks = timed(expand_fn)

    def wall_fn():
        return qzs.zen_select(q4, k3, comp1, TOP_K, float(np.sqrt(128.0)))

    wall_stats, wall_picks = timed(wall_fn)

    # the picks contract: manual == zen_select bitwise, and row 0 == the numpy top-512 of the
    # score kernel's values (read back through select_blocks' reference on the same q/k)
    pk = np.array(picks).reshape(rows, TOP_K)
    pw = np.array(wall_picks)[0]
    contract = {"manual_eq_zen_select": bool(np.array_equal(pk, pw))}
    from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as qfs

    ref = qfs.select_tiled(
        q4.astype(mx.float32),
        k3.astype(mx.float32),
        comp1,
        TOP_K,
        float(np.sqrt(128.0)),
    )
    mx.eval(ref)
    rw = np.array(ref)[0]
    differ = (pk != rw).any(axis=-1)
    contract["vs_select_tiled_rows_differing"] = int(differ.sum())
    contract["max_swap_per_row"] = int(
        max(
            (
                len(set(pk[r].tolist()) ^ set(rw[r].tolist()))
                for r in np.flatnonzero(differ)
            ),
            default=0,
        )
    )

    results = {
        "rows": rows,
        "blocks": blocks,
        "score_blocks": qzs.SCORE_BLOCKS,
        "score_bins": score_stats,
        "select": select_stats,
        "refine": refine_stats,
        "expand": expand_stats,
        "wall_zen_select": wall_stats,
        "picks_contract": contract,
        "reps": REPS,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))
    print(json.dumps(results), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
