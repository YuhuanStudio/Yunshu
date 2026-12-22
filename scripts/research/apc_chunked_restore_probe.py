"""Restore of a huge chunked SSD checkpoint (SPEC-58): write a synthetic Qwen4-shaped conversation checkpoint of ``--tokens``
tokens through the real SpillDiskStore (shared chunks), restore it, and report the phase times, peak MLX memory and
bit identity of every layer. Replays production 12-18: one restore of an 810K-token conversation hit the Metal watchdog and
took 12.3 s. Run it through gpuq (it uses the GPU); ``--dir`` (an existing directory) must be on an external disk (the checkpoint is ~25 KB/token).
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import time
from pathlib import Path

GIB = 1 << 30


def plan(tokens: int, layers: int, heads: int, dim: int) -> dict:
    """Bytes of the synthetic checkpoint: ``layers`` attention layers of bf16 K and V (1, heads, tokens, dim)."""
    per_token = layers * 2 * heads * dim * 2
    return dict(
        per_token=per_token,
        total=per_token * tokens,
        total_gib=round(per_token * tokens / GIB, 2),
    )


def _layer_arrays(mx, layer: int, tokens: int, heads: int, dim: int):
    """Deterministic K and V of one layer, so identity is checked by regenerating instead of keeping the source."""
    k = mx.random.normal((1, heads, tokens, dim), key=mx.random.key(2 * layer))
    v = mx.random.normal((1, heads, tokens, dim), key=mx.random.key(2 * layer + 1))
    return k.astype(mx.bfloat16), v.astype(mx.bfloat16)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=int, default=819200)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int, default=2)
    ap.add_argument("--dim", type=int, default=256)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--keep", action="store_true")
    ap.add_argument(
        "--extra",
        type=int,
        default=4096,
        help="capacity past the stored tokens the restore must provide (a real hit reserves room for the new turn)",
    )
    a = ap.parse_args(argv)
    p = plan(a.tokens, a.layers, a.heads, a.dim)
    root = Path(a.dir) / f"probe-{os.getpid()}"
    root.mkdir(parents=True)  # --dir itself must exist (gpuq preflights input paths)
    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")

    import mlx.core as mx
    from mlx_vlm.apc import _sequence_hash
    from mlx_vlm.models.cache import ArraysCache, KVCache

    from yunshu_engine.apc import disk_budget
    from yunshu_engine.apc_manager import SpillDiskStore

    store = SpillDiskStore(root, namespace="ns", num_workers=1)
    store.attach_budget(
        disk_budget.DiskBudget(root, cap_bytes=0, reserve_pct=0.0, reserve_min_bytes=0)
    )
    store.enable_chunks()
    rec = ArraysCache(2)
    rec.cache = [mx.ones((1, 8)), mx.ones((1, 8))]
    cache: list = [rec]
    for i in range(a.layers):
        kv = KVCache()
        kv.keys, kv.values = _layer_arrays(mx, i, a.tokens, a.heads, a.dim)
        kv.offset = a.tokens
        cache.append(kv)
    mx.eval([c.state for c in cache])
    tokens = tuple(range(1, a.tokens + 1))
    key = _sequence_hash(tokens, 0, 16)
    t0 = time.perf_counter()
    ok = store.write_now(key, tokens, 0, cache, True)
    store.flush()
    write_s = time.perf_counter() - t0
    del cache, kv, rec
    mx.clear_cache()
    mx.reset_peak_memory()
    if not ok:
        raise SystemExit("write_now failed")

    t0 = time.perf_counter()
    got = store.load_exact_cache(
        key, prefix_len=a.tokens, min_capacity_tokens=a.tokens + a.extra
    )
    mx.synchronize()
    restore_s = time.perf_counter() - t0
    if got is None:
        raise SystemExit("restore returned None (dropped)")
    peak = mx.get_peak_memory() / GIB
    restored = got[2]
    same = True
    for i in range(a.layers):
        kv = restored[1 + i]
        k, v = _layer_arrays(mx, i, a.tokens, a.heads, a.dim)
        same &= bool(mx.array_equal(kv.keys[..., : a.tokens, :], k).item())
        same &= bool(mx.array_equal(kv.values[..., : a.tokens, :], v).item())
        del k, v
    files = [f for f in root.rglob("*") if f.is_file()]
    out = dict(
        tokens=a.tokens,
        **p,
        write_s=round(write_s, 2),
        restore_s=round(restore_s, 2),
        peak_gib=round(peak, 2),
        identical=same,
        files=len(files),
    )
    print(json.dumps(out), flush=True)
    store.close() if hasattr(store, "close") else None
    if not a.keep:
        shutil.rmtree(root, ignore_errors=True)
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
