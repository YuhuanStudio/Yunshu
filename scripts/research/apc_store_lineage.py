"""SPEC-16: synchronous store time of a growing conversation's checkpoints, chunk lineage on vs off.

Three turns (T, T+step, T+2*step tokens) of one conversation, a Qwen-sized hybrid cache (``--layers`` K/V layers of
(1, 4, T, 256) bf16 plus a recurrent layer each), written through ``SpillDiskStore.write_now`` (the synchronous path of a
non-owned over-budget store) with the real 16384-token chunks. Prints store ms per turn and whether the last turn
restores bit for bit. ``--no-lineage`` is the old behaviour (every chunk hashed). CPU/GPU memory only for building."""

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

import mlx.core as mx
from mlx_vlm.apc import _sequence_hash
from mlx_vlm.models.cache import ArraysCache, KVCache

from yunshu_engine import apc_chunks
from yunshu_engine.apc import disk_budget
from yunshu_engine.apc_manager import SpillDiskStore


def build(layers, tokens, seed_arrays):
    caches = []
    for li in range(layers):
        rec = ArraysCache(2)
        rec.cache = [
            mx.ones((1, 3, 1024), mx.bfloat16),
            mx.ones((1, 8, 64, 64), mx.float32),
        ]
        caches.append(rec)
        kv = KVCache()
        kv.keys = seed_arrays[li][0][:, :, :tokens, :]
        kv.values = seed_arrays[li][1][:, :, :tokens, :]
        kv.offset = tokens
        caches.append(kv)
    return caches


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--tokens", type=int, default=100_000)
    ap.add_argument("--step", type=int, default=16_000)
    ap.add_argument("--no-lineage", action="store_true")
    ap.add_argument("--dir", default=None)
    a = ap.parse_args()
    top = a.tokens + 2 * a.step
    mx.random.seed(0)
    arrays = []
    for _ in range(a.layers):
        k = mx.random.normal((1, 4, top, 256)).astype(mx.bfloat16)
        v = mx.random.normal((1, 4, top, 256)).astype(mx.bfloat16)
        mx.eval(k, v)
        arrays.append((k, v))
    root = Path(tempfile.mkdtemp(prefix="s16_", dir=a.dir))
    try:
        store = SpillDiskStore(root, namespace="ns", num_workers=1)
        store.attach_budget(
            disk_budget.DiskBudget(
                root, cap_bytes=0, reserve_pct=0.0, reserve_min_bytes=0
            )
        )
        store.enable_chunks()
        if a.no_lineage:
            store.__dict__["_lineage"] = apc_chunks.ChunkLineage(max_entries=0)
        out = []
        for turn in range(3):
            n = a.tokens + turn * a.step
            tokens = tuple(range(1, n + 1))
            key = _sequence_hash(tokens, 0, 16)
            cache = build(a.layers, n, arrays)
            mx.eval([x for c in cache for x in c.state])
            t = time.perf_counter()
            ok = store.write_now(key, tokens, 0, cache, True)  # synchronous, MLX thread
            ms = (time.perf_counter() - t) * 1000
            store.flush()
            out.append(
                dict(turn=turn + 1, tokens=n, ok=bool(ok), store_ms=round(ms, 1))
            )
            print(json.dumps(out[-1]), flush=True)
        t = time.perf_counter()
        got = store.load_exact_cache(key, prefix_len=n)
        load_ms = (time.perf_counter() - t) * 1000
        same = got is not None and all(
            mx.array_equal(
                got[2][2 * i + 1].keys[..., :n, :], arrays[i][0][:, :, :n, :]
            ).item()
            and mx.array_equal(
                got[2][2 * i + 1].values[..., :n, :], arrays[i][1][:, :, :n, :]
            ).item()
            for i in range(a.layers)
        )
        print(
            json.dumps(
                dict(
                    lineage=not a.no_lineage,
                    restore_hit=got is not None,
                    bit_exact=same,
                    load_ms=round(load_ms),
                )
            )
        )
    finally:
        shutil.rmtree(root, ignore_errors=True)


if __name__ == "__main__":
    main()
