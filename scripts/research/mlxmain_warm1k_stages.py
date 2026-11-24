"""Warm-TTFT stage split at about 1K tokens on one tree, for an MLX-version A/B (run it with each venv's python).

One in-process engine, one prompt: a cold request stores it, then N repeats are warm (whole prefix cached). Each repeat's
client wall time and the engine's ``turn stages`` line (hit_stages) are recorded, and the medians per stage are written.
Fails closed: nonzero exit when a repeat was not a cache hit or logged no stage line.

  python scripts/research/mlxmain_warm1k_stages.py --model DIR --ctx 1024 --reps 60 --out F.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

TEXT = (
    "The lighthouse stood at the edge of the cliff, its white tower weathered by a hundred winters. "
    "Every evening the keeper climbed the spiral stairs, trimmed the wick, and watched the ships pass "
    "far below. In the morning he wrote the weather in a worn ledger. "
)


def parse_stage_line(text: str) -> dict | None:
    """The numbers of one ``turn stages`` log message (ms), or None for any other line."""
    import re

    m = re.search(
        r"turn stages: ids=(\d+) hit=(\d+) \| standing=([\d.]+) vocab=([\d.]+) add=([\d.]+) "
        r"\(lookup=([\d.]+) plan=([\d.]+) boundaries=([\d.]+) hash=([\d.]+) window=([\d.]+)\) "
        r"wait_first=([\d.]+) emit=([\d.]+) other=([\d.]+) total=([\d.]+) ms",
        text,
    )
    if not m:
        return None
    names = [
        "ids",
        "hit",
        "standing",
        "vocab",
        "add",
        "lookup",
        "plan",
        "boundaries",
        "hash",
        "window",
        "wait_first",
        "emit",
        "other",
        "total",
    ]
    return {
        k: (int(v) if k in ("ids", "hit") else float(v))
        for k, v in zip(names, m.groups(), strict=True)
    }


def summarize(rows: list[dict]) -> dict:
    """Median, min and max of every stage over the repeats (needs at least one row)."""
    if not rows:
        raise ValueError("no repeats")
    out = {}
    for key in rows[0]:
        if key in ("ids", "hit"):
            continue
        vals = [r[key] for r in rows]
        out[key] = {
            "median": round(statistics.median(vals), 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }
    return out


class _Capture(logging.Handler):
    def __init__(self):
        super().__init__()
        self.rows: list[dict] = []

    def emit(self, record):
        row = parse_stage_line(record.getMessage())
        if row is not None:
            self.rows.append(row)


async def run(args) -> int:
    from yunshu_engine.engine import Engine as VLMEngine
    from yunshu_engine.types import EngineConfig

    cap = _Capture()
    logging.getLogger().addHandler(cap)
    logging.getLogger().setLevel(logging.INFO)
    engine = VLMEngine(str(args.model), EngineConfig(prefill_step_size=2048))
    await engine.start()
    tok = engine._processor.tokenizer
    prompt = tok.decode(tok.encode(TEXT * (args.ctx // 36 + 1))[: args.ctx])
    messages = [{"role": "user", "content": prompt}]

    async def ask():
        t = time.perf_counter()
        r = await engine.generate(
            messages=messages, max_tokens=1, temperature=0, enable_thinking=False
        )
        return (time.perf_counter() - t) * 1e3, r

    await ask()  # cold: stores the prompt
    await ask()  # the first repeat (replay bookkeeping), unmeasured
    rows = []
    for i in range(args.reps):
        before = len(cap.rows)
        wall, r = await ask()
        if not r.get("cached_tokens"):
            print(f"FAIL repeat {i}: cached_tokens 0", flush=True)
            return 2
        if len(cap.rows) != before + 1:
            print(
                f"FAIL repeat {i}: {len(cap.rows) - before} stage lines (want 1)",
                flush=True,
            )
            return 3
        row = dict(cap.rows[-1])
        row["wall"] = wall
        rows.append(row)
    out = {
        "model": str(args.model),
        "ctx": args.ctx,
        "reps": args.reps,
        "prompt_ids": rows[0]["ids"],
        "hit": rows[0]["hit"],
        "stages": summarize(rows),
        "rows": rows,
    }
    args.out.write_text(json.dumps(out, indent=1))
    s = out["stages"]
    print(
        "warm1k",
        {
            k: s[k]["median"]
            for k in ("wall", "total", "add", "lookup", "wait_first", "emit")
        },
        flush=True,
    )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--ctx", type=int, default=1024)
    ap.add_argument("--reps", type=int, default=60)
    ap.add_argument("--out", type=Path, required=True)
    return asyncio.run(run(ap.parse_args(argv)))


if __name__ == "__main__":
    raise SystemExit(main())
