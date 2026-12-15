"""SPEC-13 follow-up: why did the served 450K A/B show no indexer improvement?

The served bracketed indexer_kernel was 357.5 ms (base, 32 MiB) vs 366.6 ms (cand, 1 GiB default)
over the same 30 zen_select calls — the decomposition bench predicted ~162 ms for the cand arm
(2048-row segment: 32 chunks -> 1 chunk). This probe separates the two hypotheses in a BARE job
(no engine, no 60 GB resident):

1. does YUNSHU_QSA_SCORE_BUDGET_MB resolve (get_int / _cache_bytes / cache_rows) at the serving
   shape (2048 rows, 115696 blocks)?
2. is zen_select at that shape actually ~2x faster with the default budget than with 32 MiB?
3. does holding a 40 GB resident allocation (simulating the engine's working set) make the
   1-chunk default slow down to the 32-chunk cost — the served A/B's null result?

    python scripts/research/row13_serving_check.py --out results/row13-serving-check.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def main(args) -> int:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4.kernels import qsa_zen_select as qzs

    rows, blocks, top_k = 2048, 115696, 512
    heads, dim = qzs.HEADS, qzs.DIM
    out = {"rows": rows, "blocks": blocks, "top_k": top_k}
    out["get_int_default"] = settings.get_int("YUNSHU_QSA_SCORE_BUDGET_MB")
    out["cache_bytes_default"] = qzs._cache_bytes()
    out["cache_rows_default"] = max(
        qzs.PREFILL_ROWS,
        (qzs._cache_bytes() // 4 // blocks // qzs.PREFILL_ROWS) * qzs.PREFILL_ROWS,
    )

    query = mx.random.uniform(low=-1.0, high=1.0, shape=(1, heads, rows, dim)).astype(
        mx.bfloat16
    )
    keys = mx.random.uniform(low=-1.0, high=1.0, shape=(1, 1, blocks, dim)).astype(
        mx.bfloat16
    )
    complete = mx.full((1, rows), blocks, dtype=mx.int32)
    divisor = dim**-0.5

    for resident_gb in (0, 40):
        # The served cand arm showed NO improvement although this bare job does: the hypothesis is
        # the engine's ~60 GB resident working set making the 944 MB score buffer's allocation /
        # first touch slow. Simulate: hold a resident allocation, then re-time both budgets.
        resident = None
        if resident_gb:
            resident = mx.zeros(
                (resident_gb << 20, 1024), dtype=mx.uint8
            )  # 2-D: MLX shapes are int32
            mx.eval(resident)
        for name, mb in (("default", 1024), ("32MiB", 32)):
            settings.set_override("YUNSHU_QSA_SCORE_BUDGET_MB", str(mb))
            cache_rows = max(
                qzs.PREFILL_ROWS,
                (qzs._cache_bytes() // 4 // blocks // qzs.PREFILL_ROWS)
                * qzs.PREFILL_ROWS,
            )
            mx.reset_peak_memory()
            times = []
            for _ in range(3):
                t0 = time.perf_counter()
                picked = qzs.zen_select(query, keys, complete, top_k, divisor)
                mx.eval(picked)
                times.append((time.perf_counter() - t0) * 1e3)
            key = f"resident{resident_gb}gb_{name}"
            out[key] = {
                "cache_rows": cache_rows,
                "chunks": -(-rows // cache_rows),
                "wall_ms": round(statistics.median(times), 3),
                "us_per_token": round(statistics.median(times) * 1e3 / rows, 2),
                "peak_gb": round(mx.get_peak_memory() / (1 << 30), 2),
            }
            print(
                f"[check] {key}: cache_rows {cache_rows} chunks {-(-rows // cache_rows)} "
                f"wall {out[key]['wall_ms']}ms peak {out[key]['peak_gb']}GB",
                flush=True,
            )
        del resident
        mx.eval()

    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[check] wrote {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    sys.exit(main(ap.parse_args()))
