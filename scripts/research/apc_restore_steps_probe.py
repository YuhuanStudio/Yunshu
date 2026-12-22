"""What a long SSD restore costs the rows that keep decoding beside it (SPEC-58c): synchronous block vs one chunk per round.

One MLX thread, as in the engine: every round evaluates a decode-sized piece of work (``--decode-ms``, weight-read bound
matmuls, the shape of a decode step); a restore starts after ``--warmup`` rounds. ``--mode sync`` runs the plain
``SpillDiskStore._chunked_arrays`` inside one round (what a lookup does today: every other row waits behind it);
``--mode steps`` builds the same arrays through a ``RestoreTicket`` with one ``step()`` after each round's decode work.
The record is the gap between consecutive rounds (the other row's inter-token latency) before, during and after the
restore, the restore's wall time, the peak memory and bit identity of the built arrays against the chunk sources.
``--cold`` rewrites the chunk files with F_NOCACHE (the SSD holds them, not the page cache) and, like the batch runner,
reads them with the prefetch thread first while rounds go on; the gaps of that phase are reported separately.

Synthetic checkpoint = the production Qwen4 layout (``apc_chunked_layout_probe.layout``). Run through gpuq.
"""

from __future__ import annotations

import argparse
import json
import shutil
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def gaps_between(stamps: list[float]) -> list[float]:
    return [b - a for a, b in zip(stamps, stamps[1:], strict=False)]


def summarize(
    stamps: list[float], t_begin: float, t_end: float, slack_s: float = 0.0
) -> dict:
    """Gap statistics (ms) of rounds that completed before ``t_begin``, inside [t_begin, t_end] and after it. A gap belongs to
    the window its closing stamp lies in; ``slack_s`` widens the window end so the round that finished the restore counts."""
    before, during, after = [], [], []
    for a, b in zip(stamps, stamps[1:], strict=False):
        if b < t_begin:
            before.append(b - a)
        elif b <= t_end + slack_s:
            during.append(b - a)
        else:
            after.append(b - a)

    def row(g):
        return dict(
            n=len(g),
            p50_ms=round(statistics.median(g) * 1000, 2) if g else 0.0,
            p99_ms=round(percentile(g, 0.99) * 1000, 2),
            max_ms=round(max(g) * 1000, 2) if g else 0.0,
        )

    return dict(before=row(before), during=row(during), after=row(after))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["sync", "steps"], required=True)
    ap.add_argument("--chunks", type=int, default=50)
    ap.add_argument("--tail", type=int, default=1000)
    ap.add_argument("--extra", type=int, default=4096)
    ap.add_argument("--layers", type=int, default=11)
    ap.add_argument("--decode-ms", type=float, default=12.0)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--cooldown", type=int, default=30)
    ap.add_argument("--cold", action="store_true")
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True, help="result file, JSON lines (.jsonl)")
    a = ap.parse_args(argv)
    if not a.out.endswith(".jsonl"):
        raise SystemExit("--out must be a .jsonl file")

    root = Path(a.dir) / f"restore-steps-probe-{time.time_ns()}"
    root.mkdir(parents=True)
    try:
        return run(a, root)
    finally:
        shutil.rmtree(root, ignore_errors=True)


def run(a, base_root: Path) -> int:
    import mlx.core as mx
    from apc_chunked_layout_probe import CHUNK, DISTINCT, layout, save_chunk, uncache

    from yunshu_engine import apc_chunks
    from yunshu_engine.apc_manager import SpillDiskStore
    from yunshu_engine.apc_prefetch import DiskPrefetcher
    from yunshu_engine.apc_restore import RestoreTicket

    store = SpillDiskStore(base_root, namespace="ns", num_workers=1)
    root = store.dir
    spec = layout(a.layers)
    dt = {"bf16": mx.bfloat16, "i32": mx.int32}

    def make(shape, ax, kind, seed, width):
        shp = list(shape)
        shp[ax] = width
        x = mx.random.normal(tuple(shp), key=mx.random.key(seed))
        return (x * 100).astype(dt[kind]) if kind == "i32" else x.astype(dt[kind])

    srcs = [
        {n: make(s, ax, k, 1000 * v + j, CHUNK) for j, (n, s, ax, k) in enumerate(spec)}
        for v in range(DISTINCT)
    ]
    mx.eval([x for d in srcs for x in d.values()])
    ids = []
    for c in range(a.chunks):
        cid = f"{c:032x}"
        ids.append(cid)
        save_chunk(mx, apc_chunks.chunk_path(root, cid), srcs[c % DISTINCT])
    files = [apc_chunks.chunk_path(root, cid) for cid in ids]
    if a.cold:
        for f in files:
            uncache(f)
    n = a.chunks * CHUNK + a.tail
    tail = {n_: make(s, ax, k, 7 + j, a.tail) for j, (n_, s, ax, k) in enumerate(spec)}
    mx.eval(list(tail.values()))
    mx.clear_cache()
    axes = {n_: ax for n_, _s, ax, _k in spec}
    entries = {
        n_: {
            "dtype": "BF16" if k == "bf16" else "I32",
            "shape": [*s[:ax], n, *s[ax + 1 :]],
            "data_offsets": [0, 0],
        }
        for n_, s, ax, k in spec
    }
    info = {"ids": ids, "axes": axes, "n": n}
    arrays = dict(tail)
    min_capacity = n + a.extra

    # the decode surrogate: weight-read-bound matmuls, repeated until a round takes about --decode-ms
    weights = [
        mx.random.normal((4096, 4096), key=mx.random.key(500 + i)).astype(mx.bfloat16)
        for i in range(16)
    ]
    x0 = mx.ones((1, 4096), dtype=mx.bfloat16)
    mx.eval(weights, x0)

    def decode_round(passes: int) -> None:
        y = x0
        for _ in range(passes):
            for w in weights:
                y = (y @ w) * 0.01
        mx.eval(y)

    passes = 1
    decode_round(passes)  # compile / first-use costs stay out of the calibration
    for _ in range(6):
        t0 = time.perf_counter()
        for _r in range(3):
            decode_round(passes)
        ms = (time.perf_counter() - t0) * 1000 / 3
        if ms >= a.decode_ms * 0.9 or passes >= 256:
            break
        passes = max(passes + 1, int(passes * a.decode_ms / max(ms, 0.2)))
    decode_round(passes)
    t0 = time.perf_counter()
    decode_round(passes)
    decode_ms = (time.perf_counter() - t0) * 1000

    stamps: list[float] = []
    prefetcher = DiskPrefetcher()
    mx.reset_peak_memory()
    for _ in range(a.warmup):
        decode_round(passes)
        stamps.append(time.perf_counter())

    t_begin = time.perf_counter()
    prefetch_s = 0.0
    if a.cold:
        while not prefetcher.ready(files):
            decode_round(passes)
            stamps.append(time.perf_counter())
        prefetch_s = time.perf_counter() - t_begin
    t_restore = time.perf_counter()
    unit_ms: list[float] = []
    logical = None
    if a.mode == "sync":
        decode_round(passes)
        stamps.append(time.perf_counter())
        logical = store._chunked_arrays(
            root / "ckpt", entries, arrays, info, {}, min_capacity=min_capacity
        )
        mx.synchronize()
        stamps.append(time.perf_counter())  # the round that ran the restore ends here
        rounds_in_restore = 1
    else:
        steps = store._chunked_arrays_steps(
            root / "ckpt", entries, arrays, info, {}, min_capacity
        )
        ticket = RestoreTicket(
            store,
            root / "ckpt",
            info,
            steps,
            arrays,
            [],
            tokens=(),
            extra_hash=0,
            min_capacity=min_capacity,
        )
        rounds_in_restore = 0
        while ticket.state == "running":
            decode_round(passes)
            t1 = time.perf_counter()
            ticket.step()
            mx.synchronize()
            unit_ms.append((time.perf_counter() - t1) * 1000)
            stamps.append(time.perf_counter())
            rounds_in_restore += 1
        if not ticket.done:
            raise SystemExit(f"ticket ended {ticket.state}: {ticket.reason}")
        logical = ticket.logical
        arrays = ticket.arrays
    t_end = time.perf_counter()
    if logical is None:
        raise SystemExit("restore returned None")
    peak = mx.get_peak_memory() / (1 << 30)
    for _ in range(a.cooldown):
        decode_round(passes)
        stamps.append(time.perf_counter())

    same = True
    for n_, _s, ax, _k in spec:
        full = arrays[n_]
        at = 0
        for c in range(a.chunks):
            idx = [slice(None)] * full.ndim
            idx[ax] = slice(at, at + CHUNK)
            same &= bool(
                mx.array_equal(full[tuple(idx)], srcs[c % DISTINCT][n_]).item()
            )
            at += CHUNK
        idx = [slice(None)] * full.ndim
        idx[ax] = slice(at, at + a.tail)
        same &= bool(mx.array_equal(full[tuple(idx)], tail[n_]).item())
        idx[ax] = slice(n, full.shape[ax])
        same &= not bool(mx.any(full[tuple(idx)] != 0).item())

    record = dict(
        mode=a.mode,
        cold=a.cold,
        tokens=n,
        chunks=a.chunks,
        decode_ms=round(decode_ms, 2),
        restore_wall_s=round(t_end - t_restore, 3),
        prefetch_wall_s=round(prefetch_s, 3),
        rounds_in_restore=rounds_in_restore,
        unit_ms_max=round(max(unit_ms), 1) if unit_ms else None,
        unit_ms_p50=round(statistics.median(unit_ms), 1) if unit_ms else None,
        peak_gib=round(peak, 2),
        identical=same,
        # prefetch rounds are "during" the cold wait; the restore window is reported separately
        gaps_restore=summarize(stamps, t_restore, t_end, 0.0),
        gaps_prefetch=summarize(stamps, t_begin, t_restore, 0.0) if a.cold else None,
    )
    Path(a.out).write_text(json.dumps(record) + "\n")
    print(json.dumps(record), flush=True)
    prefetcher.shutdown()
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
