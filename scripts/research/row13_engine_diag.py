"""SPEC-13 follow-up: what does the ENGINE's zen_select actually use at 450K?

The served 450K A/B showed no indexer improvement (bracketed indexer_kernel 357.5 ms base vs
366.6 ms cand over the same 30 calls) although the bare-job probe runs the identical call 1.9x
faster with the default budget (28.45 -> 15.05 ms) and the 128K served arm DID improve
(43.32 -> 34.24 us/token). A 40 GB resident simulation did not reproduce the slowdown.

This probe runs the real engine at the served shape and wraps qsa_zen_select.zen_select to record
PER CALL: rows, blocks, the cache_rows the setting formula yields AT CALL TIME, the chunks that
implies, and the call wall — with the backlog flushed BEFORE the window (the category probe's
bracket pattern), so the call's own work is isolated. Run 1 (no flush) showed the setting IS
reaching the engine (cache_rows 2304, 1 chunk) yet the 2048-row calls cost ~35 ms there against
~15 ms in the bare job. Run 2 (this): two delta turns in the same engine context at two budgets
(1024 MiB default = one 944 MB score buffer; 256 MiB = four 267 MB buffers — the size the 128K
served arm proved fast in the engine). If the per-call cost tracks the buffer size, the engine
overhead is the large score buffer's allocation under the engine's allocator state, and the
default drops to 256 MiB.

    python scripts/research/row13_engine_diag.py --out results/row13-engine-diag.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SYSTEM = "You are a helpful assistant."


def log(msg: str) -> None:
    print(f"[diag {time.strftime('%H:%M:%S')}] {msg}", flush=True)


async def main(args) -> int:
    import mlx.core as mx

    from yunshu_engine import settings

    settings.set_override("YUNSHU_DRAFT", "off")
    if args.apc_dir:
        settings.set_override("YUNSHU_APC_DISK_DIR", str(args.apc_dir))

    import prompt_len
    from memory_ab import code_doc
    from row9_kv_copy_probe import build_delta, msgs_tokens

    tok = prompt_len.load_tokenizer(args.model)
    text = prompt_len.build_text(
        tok,
        code_doc(args.seed, args.depth * 2),
        args.depth,
        suffix="\nName one function.",
        system=SYSTEM,
    )
    messages1 = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]
    log(f"depth target {args.depth}, served {msgs_tokens(tok, messages1)}")

    from yunshu_engine.arch.qwen4.kernels import qsa_zen_select as qzs
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    engine = Engine(args.model, EngineConfig())
    await engine.start()
    log("engine started")

    calls: list[dict] = []
    state = {"on": False}
    orig = qzs.zen_select

    def wrapped(query, pooled_keys, complete, top_k, divisor):
        if not state["on"]:
            return orig(query, pooled_keys, complete, top_k, divisor)
        rows = int(query.shape[2])
        blocks = int(pooled_keys.shape[2])
        # the formula zen_select itself uses (SPEC-20: the workspace is bins + candidate lists +
        # bitmaps, not the old fp32 scores; keep the reported label honest)
        mask_words = (blocks + 31) // 32
        per_row = 2 * blocks + qzs.ZEN_MAX_CAND * 4 + 4 + 12 + 2 * mask_words * 4
        cache_rows = max(
            qzs.PREFILL_ROWS,
            (qzs._cache_bytes() // per_row // qzs.PREFILL_ROWS) * qzs.PREFILL_ROWS,
        )
        # flush the backlog BEFORE the window (the category probe's bracket pattern): the call's
        # own work is then isolated from the earlier layers' queued compute
        mx.eval([query, pooled_keys, complete])
        mx.synchronize()
        t0 = time.perf_counter()
        out = orig(query, pooled_keys, complete, top_k, divisor)
        mx.eval(out)
        calls.append(
            {
                "rows": rows,
                "blocks": blocks,
                "cache_rows": cache_rows,
                "chunks": -(-rows // cache_rows),
                "budget_mb": settings.get_int("YUNSHU_QSA_SCORE_BUDGET_MB"),
                "wall_ms": round((time.perf_counter() - t0) * 1e3, 3),
            }
        )
        return out

    qzs.zen_select = wrapped

    async def run_turn(messages):
        pieces = []
        async for piece in engine.generate_stream(
            messages=messages,
            max_tokens=1,
            temperature=0,
            enable_thinking=False,
        ):
            t = piece[0] if isinstance(piece, tuple) else str(piece)
            if t:
                pieces.append(str(t))
        mx.eval()
        return "".join(pieces)

    reply1 = await run_turn(messages1)
    log(f"turn1 cold done ({len(reply1)} chars)")

    hist = messages1 + [{"role": "assistant", "content": reply1 or "ok"}]
    results = {
        "depth": args.depth,
        "span": args.span,
        "turns": {},
        "engine": __import__("yunshu_engine").__file__,
    }

    # Two delta turns in the SAME engine context, different budgets: the 944 MB one-chunk score
    # buffer (1024 MiB default at 450K) vs the 267 MB four-chunk buffer (256 MiB — the size the
    # 128K served arm proved fast in the engine). If the engine's per-call cost tracks the buffer
    # size, the 256 MiB turn's 2048-row calls drop toward the bare-job cost.
    for budget_mb in args.budgets:
        settings.set_override("YUNSHU_QSA_SCORE_BUDGET_MB", str(budget_mb))
        content, added = build_delta(
            tok, hist, args.span, args.seed + args.span + budget_mb
        )
        turn_msgs = hist + [{"role": "user", "content": content}]
        state["on"] = True
        calls.clear()
        t0 = time.perf_counter()
        out = await run_turn(turn_msgs)
        t1 = time.perf_counter()
        state["on"] = False
        log(f"budget {budget_mb} MiB: delta turn {t1 - t0:.1f}s, {len(calls)} calls")
        results["turns"][str(budget_mb)] = {
            "added_tokens": added,
            "turn_wall_ms": round((t1 - t0) * 1e3, 1),
            "calls": list(calls),
        }
        hist = turn_msgs + [{"role": "assistant", "content": out or "ok"}]

    qzs.zen_select = orig
    Path(args.out).write_text(json.dumps(results, indent=1))
    for budget_mb, turn in results["turns"].items():
        by_shape: dict = {}
        for c in turn["calls"]:
            key = (c["rows"], c["cache_rows"], c["chunks"])
            by_shape.setdefault(key, []).append(c["wall_ms"])
        for key, walls in sorted(by_shape.items()):
            log(
                f"budget {budget_mb}: rows={key[0]} cache_rows={key[1]} chunks={key[2]}: "
                f"{len(walls)} calls, wall median {sorted(walls)[len(walls) // 2]}ms "
                f"(min {min(walls)}, max {max(walls)})"
            )
    log(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--depth", type=int, default=460800)
    ap.add_argument("--span", type=int, default=2048)
    ap.add_argument(
        "--budgets",
        default="1024,256",
        help="comma-separated YUNSHU_QSA_SCORE_BUDGET_MB values; one delta turn each",
    )
    ap.add_argument("--seed", type=int, default=83001)
    ap.add_argument("--apc-dir", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.budgets = [int(x) for x in a.budgets.split(",")]
    sys.exit(asyncio.run(main(a)))
