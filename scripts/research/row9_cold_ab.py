"""SPEC-8 Part A served check: 128K cold TTFT + cold-prefill growth events, base vs branch.

One cold turn per job (fresh engine, unique seed -> APC miss -> cold prefill of the calibrated
depth), tracking the QSA K/V buffers through the cold prefill:

- TTFT = request start -> first streamed token; wall = the whole turn;
- per-``update_and_fetch`` offset/capacity/n_new; ``growth_events`` = calls whose capacity grew
  INSIDE the call with a buffer already present (the concatenate growth the fix removes);
  ``reserve_pads`` = between-call capacity jumps (the one-time prompt-end reserve);
- the depth served (tokenizer-verified exact, ``prompt_len.build_text``).

The engine code under test comes from ``--src`` (one shared .venv for both arms, the only
variable is the tree's ``python/``), the pattern SPEC-2's A/B used. With the fix the QSAKVCache
row reserves the prompt end (family-declared ``defer_cache_types``): growth_events 0, one
reserve pad. Without it: one growth per 2048-token segment after the first (63 at 128K).

    python scripts/research/row9_cold_ab.py --src <tree> --model DIR --depth 131072 \
        --tag base-r1 --seed 71001 --out results/row9-cold-ab-base-r1.json

Probes only; no engine change. GPU only through gpuq (--quiet, declared mem-gb).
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
    print(f"[coldab {time.strftime('%H:%M:%S')}] {msg}", flush=True)


async def main(args) -> int:
    if args.src:
        # the engine code under test: --src wins over this worktree's python/
        sys.path.insert(0, str(Path(args.src) / "python"))

    import mlx.core as mx

    import yunshu_engine

    log(f"yunshu_engine from: {yunshu_engine.__file__}")

    from yunshu_engine import settings

    settings.set_override("YUNSHU_DRAFT", "off")
    if args.apc_dir:
        # this job's own APC SSD tier: the cold turn's checkpoint must not pollute
        # production's cache directory (the turn is cold regardless; the dir is cleaned after)
        settings.set_override("YUNSHU_APC_DISK_DIR", str(args.apc_dir))

    import prompt_len
    from memory_ab import code_doc
    from row9_kv_copy_probe import msgs_tokens

    tok = prompt_len.load_tokenizer(args.model)
    text = prompt_len.build_text(
        tok,
        code_doc(args.seed, args.depth * 2),
        args.depth,
        suffix="\nName one function.",
        system=SYSTEM,
    )
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": text},
    ]
    depth_served = msgs_tokens(tok, messages)
    log(f"depth target {args.depth}, served {depth_served}")
    if abs(depth_served - args.depth) > 8:
        log("FATAL: depth calibration off")
        return 2

    from yunshu_engine.arch.qwen4.family import qwen4_first_module
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    QSAKVCache = qwen4_first_module("language").QSAKVCache

    records: list[dict] = []
    tracking = {"on": False}
    orig_update = QSAKVCache.update_and_fetch

    def wrapped_update(self, keys, values):
        if not tracking["on"]:
            return orig_update(self, keys, values)
        kb = self._k if hasattr(self, "_k") else self.keys
        cap_b = int(kb.shape[-2]) if kb is not None else 0
        off_b = int(self.offset)
        n_new = int(keys.shape[-2]) if keys is not None and keys.ndim >= 3 else 0
        out = orig_update(self, keys, values)
        ka = self._k if hasattr(self, "_k") else self.keys
        cap_a = int(ka.shape[-2]) if ka is not None else 0
        records.append(
            {
                "off_before": off_b,
                "cap_before": cap_b,
                "cap_after": cap_a,
                "n_new": n_new,
            }
        )
        return out

    QSAKVCache.update_and_fetch = wrapped_update

    engine = Engine(args.model, EngineConfig())
    await engine.start()

    tracking["on"] = True
    records.clear()
    t0 = time.perf_counter()
    ttft = None
    pieces = 0
    async for piece in engine.generate_stream(
        messages=messages,
        max_tokens=1,
        temperature=0,
        enable_thinking=False,
    ):
        pieces += 1
        if ttft is None:
            ttft = time.perf_counter() - t0
    t1 = time.perf_counter()
    tracking["on"] = False
    mx.eval()

    growth = [
        r for r in records if r["cap_before"] > 0 and r["cap_after"] > r["cap_before"]
    ]
    pads = 0
    prev_cap = None
    for r in records:
        if prev_cap is not None and r["cap_before"] > prev_cap:
            pads += 1
        prev_cap = max(prev_cap or 0, r["cap_after"])
    growth_bytes = sum(r["cap_before"] for r in growth)

    results = {
        "tag": args.tag,
        "src": args.src or str(Path(__file__).resolve().parents[2]),
        "engine_file": yunshu_engine.__file__,
        "depth_target": args.depth,
        "depth_served": depth_served,
        "seed": args.seed,
        "ttft_s": round(ttft, 3) if ttft is not None else None,
        "wall_s": round(t1 - t0, 3),
        "pieces": pieces,
        "update_calls": len(records),
        "growth_events": len(growth),
        "growth_capacity_rows": growth_bytes,
        "reserve_pads": pads,
        "first_call": records[0] if records else None,
        "last_call": records[-1] if records else None,
        "max_cap": max((r["cap_after"] for r in records), default=0),
    }
    QSAKVCache.update_and_fetch = orig_update
    Path(args.out).write_text(json.dumps(results, indent=1))
    log(
        f"tag {args.tag}: ttft {results['ttft_s']}s wall {results['wall_s']}s "
        f"calls {len(records)} growth {len(growth)} pads {pads} max_cap {results['max_cap']}"
    )
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--src", default="", help="tree whose python/ is the engine under test"
    )
    ap.add_argument("--model", required=True)
    ap.add_argument("--depth", type=int, default=131072)
    ap.add_argument("--seed", type=int, default=71001)
    ap.add_argument("--tag", required=True)
    ap.add_argument(
        "--apc-dir",
        default="",
        help="per-job APC SSD tier dir (probe-owned, cleaned after)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="CPU-only: calibrate the depth and resolve the cache class, then stop",
    )
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.dry_run:
        if a.src:
            sys.path.insert(0, str(Path(a.src) / "python"))
        import prompt_len
        from memory_ab import code_doc
        from row9_kv_copy_probe import msgs_tokens

        tok = prompt_len.load_tokenizer(a.model)
        text = prompt_len.build_text(
            tok,
            code_doc(a.seed, a.depth * 2),
            a.depth,
            suffix="\nName one function.",
            system=SYSTEM,
        )
        served = msgs_tokens(
            tok,
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": text},
            ],
        )
        from yunshu_engine.arch.qwen4.family import qwen4_first_module

        cls = qwen4_first_module("language").QSAKVCache
        Path(a.out).write_text(
            json.dumps(
                {
                    "dry_run": True,
                    "depth_target": a.depth,
                    "depth_served": served,
                    "cache_class": cls.__name__,
                    "tag": a.tag,
                },
                indent=1,
            )
        )
        log(f"dry-run OK: served {served}, cache {cls.__name__}, wrote {a.out}")
        sys.exit(0)
    sys.exit(asyncio.run(main(a)))
