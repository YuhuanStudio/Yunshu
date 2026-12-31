"""SPEC-13 step 1: decompose the QSA indexer (zen_select) at depth — where the 10-15x roofline goes.

Synthetic inputs at the real shapes (the model config: indexer_compress_ratio 4, indexer_budget 2048
tokens -> top_k 512 blocks, indexer_n_heads 4, indexer_head_dim 128): blocks = 8192 / 32768 /
115200 (32K / 128K / 450K), rows = 512 / 2048. Per shape and per CACHE_BYTES (32 MiB default /
256 MiB / 1 GiB):

- score / select / expand ms per call, two ways: amortized (R calls queued, one eval — the
  kernel's own rate) and per-call-eval (standalone, overstates small kernels per the microbench
  rule — both reported, the served cell decides);
- the batch + sync count (cache_rows = max(64, CACHE_BYTES//4//blocks//64*64); batches =
  ceil(rows/cache_rows) per QSA layer, x10 layers per span);
- the whole zen_select wall WITH the per-chunk eval (the production path) and WITHOUT it (the
  eval/sync cost isolated) — the no-eval variant's picks must equal zen_select's (the contract);
- peak memory per variant (mx.reset_peak_memory / get_peak_memory).

The budget is set through YUNSHU_QSA_SCORE_BUDGET_MB (the setting SPEC-13 introduced; this bench
predates it and monkeypatched the old CACHE_BYTES constant — set_override keeps the real call path).

    python scripts/research/row13_indexer_decomp.py --out results/row13-decomp.json

Probes only; no engine change. GPU only through gpuq (--quiet). --dry-run prints the planned grid
and the cache_rows arithmetic on CPU and exits non-zero on any failure.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

TOP_K = 512
BLOCKS_GRID = (8192, 32768, 115200)
ROWS_GRID = (512, 2048)
CACHE_VARIANTS = (("32MiB", 32 << 20), ("256MiB", 256 << 20), ("1GiB", 1 << 30))
LAYERS_PER_SPAN = 10  # Qwen4-35B-A3B: 10 QSA layers (full_attention_interval 4 of 40)


def log(msg: str) -> None:
    print(f"[decomp {time.strftime('%H:%M:%S')}] {msg}", flush=True)


def cache_rows_for(cache_bytes: int, blocks: int, prefill_rows: int) -> int:
    return max(
        prefill_rows, (cache_bytes // 4 // blocks // prefill_rows) * prefill_rows
    )


def main(args) -> int:
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4.kernels import qsa_zen_select as zen

    heads, dim, prefill_rows = zen.HEADS, zen.DIM, zen.PREFILL_ROWS
    score_threads, select_threads = zen.SCORE_THREADS, zen.SELECT_THREADS
    score_blocks, max_steps, min_groups = (
        zen.SCORE_BLOCKS,
        zen.MAX_STEPS,
        zen.MIN_SCORE_GROUPS,
    )

    if args.dry_run:
        plan = []
        for blocks in BLOCKS_GRID:
            for rows in ROWS_GRID:
                for name, cb in CACHE_VARIANTS:
                    cr = cache_rows_for(cb, blocks, prefill_rows)
                    plan.append(
                        {
                            "blocks": blocks,
                            "rows": rows,
                            "cache": name,
                            "cache_rows": cr,
                            "batches_per_layer": -(-rows // cr),
                            "syncs_per_span": 10 * -(-rows // cr),
                        }
                    )
        Path(args.out).write_text(json.dumps({"dry_run": True, "plan": plan}, indent=1))
        for p in plan:
            log(
                f"{p['blocks']} blocks x {p['rows']} rows, {p['cache']}: "
                f"cache_rows {p['cache_rows']}, {p['batches_per_layer']} batches/layer, "
                f"{p['syncs_per_span']} syncs/span"
            )
        log(f"dry-run OK, wrote {args.out}")
        return 0

    results = {
        "shapes": {},
        "meta": {
            "top_k": TOP_K,
            "heads": heads,
            "dim": dim,
            "compress_ratio": 4,
            "reps": args.reps,
            "amortize_reps": args.amort,
        },
    }

    divisor = dim**-0.5

    def make_inputs(rows: int, blocks: int):
        query = mx.random.uniform(
            low=-1.0, high=1.0, shape=(1, heads, rows, dim)
        ).astype(mx.bfloat16)
        keys = mx.random.uniform(low=-1.0, high=1.0, shape=(1, 1, blocks, dim)).astype(
            mx.bfloat16
        )
        complete = mx.full((1, rows), blocks, dtype=mx.int32)
        return query, keys, complete

    def chunk_geometry(rows: int, blocks: int, cache_rows: int, lo: int):
        """The score/select/expand launch geometry for chunk [lo:lo+cache_rows] — copied from
        zen_select's loop so the bench times the production shapes exactly."""
        hi = min(lo + cache_rows, rows)
        n = hi - lo
        row_tiles = n // prefill_rows
        block_tiles = (blocks + score_blocks - 1) // score_blocks
        steps = min(max_steps, max(1, -(-row_tiles * block_tiles // min_groups)))
        mask_words = (blocks + 31) // 32
        score_grid = (
            -(-block_tiles // steps) * score_threads,
            row_tiles * score_threads,
            1,
        )
        sel_grid = (n * select_threads, 1, 1)
        return n, row_tiles, block_tiles, steps, mask_words, score_grid, sel_grid

    def time_kernel(fn, reps: int):
        """(amortized_ms, per_call_eval_ms): amortized queues `reps` calls then one eval;
        per-call-eval evals after every call (the standalone, overstated number)."""
        outs = [fn() for _ in range(reps)]
        mx.eval(outs)
        t0 = time.perf_counter()
        mx.eval(outs)
        amort = (time.perf_counter() - t0) * 1e3 / reps
        times = []
        for _ in range(reps):
            t0 = time.perf_counter()
            o = fn()
            mx.eval(o)
            times.append((time.perf_counter() - t0) * 1e3)
        return amort, statistics.median(times)

    for blocks in BLOCKS_GRID:
        for rows in ROWS_GRID:
            query, keys_src, complete = make_inputs(rows, blocks)
            shape_key = f"{blocks}x{rows}"
            entry = {"blocks": blocks, "rows": rows, "variants": {}}
            results["shapes"][shape_key] = entry

            # the real zen_select's picks at the default budget — the contract reference
            settings.set_override(
                "YUNSHU_QSA_SCORE_BUDGET_MB", str(CACHE_VARIANTS[0][1] >> 20)
            )
            mx.reset_peak_memory()
            ref = zen.zen_select(query, keys_src, complete, TOP_K, divisor)
            ref_picks = mx.contiguous(ref)
            mx.eval(ref_picks)

            for name, cache_bytes in CACHE_VARIANTS:
                settings.set_override(
                    "YUNSHU_QSA_SCORE_BUDGET_MB", str(cache_bytes >> 20)
                )
                cr = cache_rows_for(cache_bytes, blocks, prefill_rows)
                batches = -(-rows // cr)
                v = {
                    "cache_rows": cr,
                    "batches_per_layer": batches,
                    "syncs_per_span": batches * LAYERS_PER_SPAN,
                }

                # whole-function walls: with the per-chunk eval (production) and without
                walls = {"with_eval": [], "without_eval": []}
                picks_ok = True
                for _ in range(args.reps):
                    t0 = time.perf_counter()
                    got = zen.zen_select(query, keys_src, complete, TOP_K, divisor)
                    mx.eval(got)
                    walls["with_eval"].append((time.perf_counter() - t0) * 1e3)
                    if name == CACHE_VARIANTS[0][0]:
                        picks_ok = bool(
                            mx.array_equal(
                                mx.contiguous(got).view(mx.int32),
                                ref_picks.view(mx.int32),
                            )
                            .all()
                            .item()
                        )
                # no-eval variant: the same loop with mx.eval(picked) removed, one eval at the end
                q = mx.contiguous(query.transpose(0, 2, 1, 3)).reshape(rows, heads, dim)
                ks = mx.contiguous(keys_src.reshape(1, blocks, dim))
                comp = mx.contiguous(complete.astype(mx.int32).reshape(-1))
                div = zen._divisor(divisor)

                def no_eval_loop(eval_each: bool):
                    chunks = []
                    for lo in range(0, rows, cr):
                        n, row_tiles, block_tiles, steps, mask_words, sgrid, selgrid = (
                            chunk_geometry(rows, blocks, cr, lo)
                        )
                        off = mx.array([lo, n, 0, steps, mask_words], dtype=mx.int32)
                        scores = zen._kernel("score", TOP_K)(
                            inputs=[q, ks, comp, div, off],
                            grid=sgrid,
                            threadgroup=(score_threads, 1, 1),
                            output_shapes=[(n, blocks)],
                            output_dtypes=[mx.float32],
                        )[0]
                        bits = zen._kernel("select", TOP_K)(
                            inputs=[scores, comp, off],
                            grid=selgrid,
                            threadgroup=(select_threads, 1, 1),
                            output_shapes=[(n, (blocks + 31) // 32)],
                            output_dtypes=[mx.uint32],
                        )[0]
                        picked = zen._kernel("expand", TOP_K)(
                            inputs=[bits, comp, off],
                            grid=selgrid,
                            threadgroup=(select_threads, 1, 1),
                            output_shapes=[(n * TOP_K,)],
                            output_dtypes=[mx.int32],
                        )[0].reshape(n, TOP_K)
                        if eval_each:
                            mx.eval(picked)
                        chunks.append(picked)
                    out = mx.concatenate(chunks, axis=0).reshape(1, rows, TOP_K)
                    mx.eval(out)
                    return out

                times = {"with_eval": [], "without_eval": []}
                for _ in range(args.reps):
                    t0 = time.perf_counter()
                    no_eval_loop(True)
                    times["with_eval"].append((time.perf_counter() - t0) * 1e3)
                    t0 = time.perf_counter()
                    ne = no_eval_loop(False)
                    times["without_eval"].append((time.perf_counter() - t0) * 1e3)
                ne_picks = mx.contiguous(ne)
                if name == CACHE_VARIANTS[0][0]:
                    picks_ok = picks_ok and bool(
                        mx.array_equal(
                            ne_picks.view(mx.int32), ref_picks.view(mx.int32)
                        )
                        .all()
                        .item()
                    )
                v["wall_with_eval_ms"] = round(statistics.median(walls["with_eval"]), 3)
                v["wall_no_eval_fn_ms"] = round(
                    statistics.median(times["with_eval"]), 3
                )
                v["wall_no_eval_loop_ms"] = round(
                    statistics.median(times["without_eval"]), 3
                )
                v["us_per_token_with_eval"] = round(
                    v["wall_with_eval_ms"] * 1e3 / rows, 2
                )
                v["picks_equal_real_fn"] = picks_ok

                # per-kernel timing at THIS variant's chunk size (the production chunk shape)
                n, row_tiles, block_tiles, steps, mask_words, sgrid, selgrid = (
                    chunk_geometry(rows, blocks, cr, 0)
                )
                off0 = mx.array([0, n, 0, steps, mask_words], dtype=mx.int32)
                scores0 = zen._kernel("score", TOP_K)(
                    inputs=[q, ks, comp, div, off0],
                    grid=sgrid,
                    threadgroup=(score_threads, 1, 1),
                    output_shapes=[(n, blocks)],
                    output_dtypes=[mx.float32],
                )[0]
                mx.eval(scores0)

                def score_fn():
                    return zen._kernel("score", TOP_K)(
                        inputs=[q, ks, comp, div, off0],
                        grid=sgrid,
                        threadgroup=(score_threads, 1, 1),
                        output_shapes=[(n, blocks)],
                        output_dtypes=[mx.float32],
                    )[0]

                def select_fn():
                    return zen._kernel("select", TOP_K)(
                        inputs=[scores0, comp, off0],
                        grid=selgrid,
                        threadgroup=(select_threads, 1, 1),
                        output_shapes=[(n, mask_words)],
                        output_dtypes=[mx.uint32],
                    )[0]

                bits0 = select_fn()
                mx.eval(bits0)

                def expand_fn():
                    return zen._kernel("expand", TOP_K)(
                        inputs=[bits0, comp, off0],
                        grid=selgrid,
                        threadgroup=(select_threads, 1, 1),
                        output_shapes=[(n * TOP_K,)],
                        output_dtypes=[mx.int32],
                    )[0]

                # amortized queue depth bounded by ~2 GiB of outputs
                out_bytes = n * blocks * 4
                amort = max(1, min(args.amort, (2 << 30) // max(out_bytes, 1)))
                s_am, s_pc = time_kernel(score_fn, amort)
                t_am, t_pc = time_kernel(select_fn, amort)
                e_am, e_pc = time_kernel(expand_fn, max(1, amort))
                v["kernels"] = {
                    "score": {
                        "amort_ms": round(s_am, 4),
                        "per_call_eval_ms": round(s_pc, 4),
                        "us_per_token_amort": round(s_am * 1e3 / rows, 3),
                    },
                    "select": {
                        "amort_ms": round(t_am, 4),
                        "per_call_eval_ms": round(t_pc, 4),
                        "us_per_token_amort": round(t_am * 1e3 / rows, 3),
                    },
                    "expand": {
                        "amort_ms": round(e_am, 4),
                        "per_call_eval_ms": round(e_pc, 4),
                    },
                    "chunk_rows": n,
                    "score_grid": list(sgrid),
                    "steps": steps,
                }
                v["peak_memory_gb"] = round(mx.get_peak_memory() / (1 << 30), 2)
                mx.reset_peak_memory()
                entry["variants"][name] = v
                log(
                    f"{shape_key} {name}: cache_rows {cr} batches {batches} "
                    f"wall_with_eval {v['wall_with_eval_ms']}ms "
                    f"no_eval {v['wall_no_eval_loop_ms']}ms "
                    f"score {s_am:.3f}/{s_pc:.3f} select {t_am:.3f}/{t_pc:.3f} "
                    f"expand {e_am:.3f}/{e_pc:.3f} ms (amort/eval) picks_ok {picks_ok}"
                )

            settings.set_override(
                "YUNSHU_QSA_SCORE_BUDGET_MB", str(CACHE_VARIANTS[0][1] >> 20)
            )
            mx.reset_peak_memory()

    Path(args.out).write_text(json.dumps(results, indent=1))
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--amort", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    sys.exit(main(a))
