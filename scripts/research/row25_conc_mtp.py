"""SPEC-25 Part B measurement: concurrent decode (c4, c8) on the real engine with MTP on.

One engine run per arm (--src selects the tree whose python/ is the engine under test; the probe
logic is this file, identical for both arms): a warmup burst, then one measured burst per row count
(temperature=0, the same code prompt on every row — the concurrent_step_split convention), reporting
per burst:

- agg_tok_s: streamed pieces / wall (pieces as the token proxy, the concurrent_step_split convention);
- drafted share: the driver's drafted-positions delta over the pieces (0 = MTP drafted nothing);
- acceptance: the driver's accepted delta over the drafted delta;
- the multi-row _depths pick histogram (what the allocator chose) and the SPEC-25 re-probe's
  engagement proof: multi-row _probe_depth calls and the uniform-depth rounds it returned;
- text_sha per row: the verify window keeps the target's tokens at any depth, so the base and cand
  arms must produce identical text at the same row count.

Fails closed (exit 1) when a burst ran fewer than max(50, per-row pieces//3) multi-row steps (the
burst died or never ran concurrently; the per-row floor is acceptance-proof — a burst runs
~pieces/(1+acceptance) rounds), or when no driver was ever seen. YUNSHU_DRAFT stays at its default
(Flash-Next runs the checkpoint MTP head — the thing under measurement); APC is pinned off so no
burst reuses another's checkpoint.

    python scripts/research/row25_conc_mtp.py --src <tree> --model DIR --rows 4,8 --tokens 512 \
        --out results/row25-conc-mtp-base.json

GPU only through gpuq (--quiet, declared mem-gb).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

CODE = (
    "Write a complete Python module that implements a thread-safe LRU cache with type hints, "
    "docstrings and unit tests. Do not stop early."
)


def log(msg: str) -> None:
    print(f"[s25 {time.strftime('%H:%M:%S')}] {msg}", flush=True)


async def main(args) -> int:
    if args.src:
        sys.path.insert(0, str(Path(args.src) / "python"))

    from yunshu_engine import settings
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver.driver import RoundDriver
    from yunshu_engine.types import EngineConfig

    if args.dry_run:
        assert hasattr(RoundDriver, "_depths") and hasattr(RoundDriver, "_probe_depth")
        rows = [int(x) for x in args.rows.split(",")]
        print(f"dry-run OK: SPEC-25 conc-MTP probe; rows {rows} tokens {args.tokens}")
        return 0

    settings.set_override("YUNSHU_APC_MEMORY_GB", "1.0")
    settings.set_override("YUNSHU_APC_DISK", False)
    # YUNSHU_DRAFT stays unset: Flash-Next runs the checkpoint MTP head (arch MEASURED_DRAFT)

    engine = Engine(args.model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    log("engine started")

    # engagement recorders: the driver instance, the multi-row pick histogram, the probe rounds
    rec: dict = {
        "driver": None,
        "steps": 0,
        "picks": Counter(),
        "probe_calls": 0,
        "probe_hits": Counter(),
    }
    depths_orig = RoundDriver._depths
    probe_orig = RoundDriver._probe_depth

    def depths(self, ready):
        out = depths_orig(self, ready)
        if rec["driver"] is None:
            rec["driver"] = self
        if len(self.batch.rows) >= 2:
            rec["steps"] += 1
            rec["picks"][tuple(sorted(out, reverse=True))] += 1
        return out

    def probe(self, fixed, ready, probs, curve, picked):
        out = probe_orig(self, fixed, ready, probs, curve, picked)
        if fixed >= 2:
            rec["probe_calls"] += 1
            if out is not None:
                rec["probe_hits"][tuple(sorted(out, reverse=True))] += 1
        return out

    RoundDriver._depths = depths
    RoundDriver._probe_depth = probe

    texts: dict[tuple, list] = {}

    async def one(tag, i: int, max_tokens: int) -> int:
        n = 0
        async for piece in engine.generate_stream(
            messages=[{"role": "user", "content": CODE}],
            max_tokens=max_tokens,
            temperature=0,
            enable_thinking=False,
        ):
            n += 1
            texts.setdefault(tag, []).append(str(piece))
        return n

    results: dict = {
        "model": args.model,
        "src": args.src or str(Path(__file__).resolve().parents[2]),
        "engine": __import__("yunshu_engine").__file__,
        "tokens_per_row": args.tokens,
        "bursts": {},
    }

    for rows in [int(x) for x in args.rows.split(",")]:
        # warmup burst: the batch forms and the cost curve warms (COST_WARM_STEPS skip the first steps)
        await asyncio.gather(*(one(("w", rows, i), i, 24) for i in range(rows)))
        driver = rec["driver"]
        if driver is None:
            print("FAIL: no multi-row or lone decode step ever ran", file=sys.stderr)
            return 1
        pk0, ph0, pc0 = dict(rec["picks"]), dict(rec["probe_hits"]), rec["probe_calls"]
        d0, a0, st0 = driver.drafted, driver.accepted, rec["steps"]
        log(f"c{rows} warmup done; measured burst now")
        t0 = time.perf_counter()
        got = await asyncio.gather(
            *(one((rows, i), i, args.tokens) for i in range(rows))
        )
        wall = time.perf_counter() - t0
        tokens = sum(got)
        steps = rec["steps"] - st0
        drafted = driver.drafted - d0
        accepted = driver.accepted - a0
        burst = {
            "rows": rows,
            "wall_s": round(wall, 2),
            "pieces": tokens,
            "agg_tok_s": round(tokens / wall, 1) if wall > 0 else None,
            "steps": steps,
            "drafted": drafted,
            "accepted": accepted,
            "drafted_share": round(drafted / tokens, 3) if tokens else None,
            "acceptance": round(accepted / drafted, 3) if drafted else None,
            "picks": {
                str(list(k)): rec["picks"][k] - pk0.get(k, 0)
                for k in rec["picks"]
                if rec["picks"][k] > pk0.get(k, 0)
            },
            "probe_calls": rec["probe_calls"] - pc0,
            "probe_hits": {
                str(list(k)): rec["probe_hits"][k] - ph0.get(k, 0)
                for k in rec["probe_hits"]
                if rec["probe_hits"][k] > ph0.get(k, 0)
            },
            "text_sha": [
                hashlib.sha1("".join(texts.get((rows, i), [])).encode()).hexdigest()[
                    :12
                ]
                for i in range(rows)
            ],
        }
        results["bursts"][f"c{rows}"] = burst
        log(
            f"c{rows}: {tokens} pieces in {wall:.1f}s ({burst['agg_tok_s']} tok/s), "
            f"drafted share {burst['drafted_share']}, acceptance {burst['acceptance']}, "
            f"probe hits {sum(burst['probe_hits'].values())}"
        )
        # the floor is per ROW and acceptance-proof: a burst runs ~per-row pieces/(1+acceptance)
        # rounds, and acceptance is not known before the run (0 -> per-row pieces, ~2 -> a third of
        # them). The first submission's floor was tokens//8 — total pieces over the row count, which
        # demanded ~all rounds and failed a fully concurrent plain burst by one step (1212-220545:
        # 511 steps for 8 rows x 512 pieces). Below max(50, per-row//3) the burst died or never ran
        # concurrently — the failure this probe must not report as a number.
        per_row = tokens // rows if rows else tokens
        if steps < max(50, per_row // 3):
            print(
                f"FAIL: c{rows} ran {steps} steps for {per_row} pieces/row (burst died or was not concurrent)",
                file=sys.stderr,
            )
            return 1

    RoundDriver._depths = depths_orig
    RoundDriver._probe_depth = probe_orig
    Path(args.out).write_text(json.dumps(results, indent=1))
    print(json.dumps(results), flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--src", default="", help="tree whose python/ is the engine under test"
    )
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--rows", default="4,8", help="comma-separated concurrent row counts"
    )
    ap.add_argument(
        "--tokens", type=int, default=512, help="max_tokens per row per burst"
    )
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sys.exit(asyncio.run(main(a)))
