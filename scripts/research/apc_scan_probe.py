"""Cost of the first exact-prefix lookup after a restart (gpuq job; synthetic entries, a scratch dir, never the production tier).

  apc_scan_probe.py [--entries 44] [--tokens 250000] [--dir SCRATCH]

Writes ``--entries`` exact checkpoints (``--tokens`` tokens each, tiny KV arrays) into a scratch dir, then opens a FRESH store on it (a
restart: no parsed metadata) and times: the first ``find_exact_prefix`` (cold: every entry's header and token list are read and parsed),
the second (warm: compare only), and with cProfile how the cold call splits. Prints one JSON line.
"""

from __future__ import annotations

import argparse
import cProfile
import io
import json
import pstats
import shutil
import sys
import tempfile
import threading
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--entries", type=int, default=44)
    ap.add_argument("--tokens", type=int, default=250_000)
    ap.add_argument("--dir", type=Path, default=None)
    ap.add_argument(
        "--warm",
        action="store_true",
        help="finish the background meta warm-up before the timed lookup",
    )
    a = ap.parse_args()
    from mlx_vlm.apc import _sequence_hash
    from mlx_vlm.models.cache import KVCache

    from yunshu_engine.apc_manager import SpillDiskStore

    root = a.dir or Path(tempfile.mkdtemp(prefix="apcscan-"))
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    head = rng.integers(1, 150000, 4000, dtype=np.int32)  # a shared system-prompt head
    block = 16
    store = SpillDiskStore(root, namespace="ns", num_workers=1)
    for _i in range(a.entries):
        toks = np.concatenate(
            [head, rng.integers(1, 150000, a.tokens - len(head), dtype=np.int32)]
        )
        kv = KVCache()
        kv.keys = mx.ones((1, 2, 32, 4), dtype=mx.bfloat16)
        kv.values = mx.ones((1, 2, 32, 4), dtype=mx.bfloat16)
        kv.offset = 32
        t = tuple(int(x) for x in toks)
        assert store.write_now(_sequence_hash(t, 0, block), t, 0, [kv], True)
    store.flush()
    last = toks
    del store
    fresh = SpillDiskStore(root, namespace="ns", num_workers=1)  # the restarted engine
    prompt = np.concatenate([last, rng.integers(1, 150000, 2000, dtype=np.int32)])
    ident = threading.current_thread().name
    if a.warm:
        t_w = time.perf_counter()
        fresh.warm_exact_meta().join()
        print(f"warm-up {time.perf_counter() - t_w:.3f} s", flush=True)
    t0 = time.perf_counter()
    prof = cProfile.Profile()
    prof.enable()
    hit1 = fresh.find_exact_prefix(prompt, extra_hash=0, block_size=block)
    prof.disable()
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    hit2 = fresh.find_exact_prefix(prompt, extra_hash=0, block_size=block)
    warm = time.perf_counter() - t0
    buf = io.StringIO()
    pstats.Stats(prof, stream=buf).sort_stats("cumulative").print_stats(12)
    top = [
        ln
        for ln in buf.getvalue().splitlines()
        if "apc_manager" in ln or "numpy" in ln or "{" in ln
    ][:10]
    print(
        json.dumps(
            {
                "entries": a.entries,
                "tokens": a.tokens,
                "thread": ident,
                "cold_s": round(cold, 3),
                "warm_s": round(warm, 4),
                "hit": hit1 == hit2 and hit1 is not None,
                "top": top,
            }
        ),
        flush=True,
    )
    if a.dir is None:
        shutil.rmtree(root, ignore_errors=True)
    return 0 if hit1 == hit2 and hit1 is not None else 1


if __name__ == "__main__":
    sys.exit(main())
