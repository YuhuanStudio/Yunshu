"""Where the time of a chunked restore goes (SPEC-58b), on the real production layout (44 per-token arrays, 16384-token chunks).

Phases, each timed with its own synchronisation, on the same files ``apc_chunked_layout_probe`` writes:
  raw     read the chunk files with plain file reads (SSD / page-cache throughput, no MLX)
  zero    allocate the 44 padded arrays (mx.zeros) and evaluate them (first-touch + fill, bytes / s)
  load    mx.load every chunk and evaluate its arrays into memory (safetensors map + read, no copy into the padded arrays)
  copy    slice-update the in-memory pieces into the padded arrays, one evaluation per chunk (pure device copy)
  fused   the shipped path: lazy load + copy together, one evaluation per 256 MiB
Prints one JSON line per phase to stdout and ``--out`` (a .jsonl). Run through gpuq; ``--dir`` must exist on an external disk.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from apc_chunked_layout_probe import CHUNK, DISTINCT, layout, save_chunk  # noqa: E402

GIB = 1 << 30


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=50)
    ap.add_argument("--extra", type=int, default=4096)
    ap.add_argument("--layers", type=int, default=11)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    root = Path(a.dir) / f"decomp-{time.time_ns()}"
    root.mkdir(parents=True)
    out = open(a.out, "w")  # noqa: SIM115

    def emit(**kw):
        line = json.dumps(kw)
        print(line, flush=True)
        out.write(line + "\n")
        out.flush()

    import mlx.core as mx

    spec = layout(a.layers)
    dt = {"bf16": mx.bfloat16, "i32": mx.int32}
    srcs = []
    for v in range(DISTINCT):
        d = {}
        for j, (n, s, _ax, k) in enumerate(spec):
            x = mx.random.normal(s, key=mx.random.key(1000 * v + j))
            d[n] = (x * 100).astype(dt[k]) if k == "i32" else x.astype(dt[k])
        mx.eval(list(d.values()))
        srcs.append(d)
    paths = []
    for c in range(a.chunks):
        p = root / f"chunk_{c:032x}.apcchunk"
        save_chunk(mx, p, srcs[c % DISTINCT])
        paths.append(p)
    del srcs
    mx.clear_cache()
    chunk_bytes = sum(p.stat().st_size for p in paths)
    emit(phase="setup", chunks=a.chunks, chunk_gib=round(chunk_bytes / GIB, 2))

    # raw file reads (page cache or SSD, whichever the files are in)
    t0 = time.perf_counter()
    for p in paths:
        with open(p, "rb") as f:
            while f.read(64 << 20):
                pass
    raw = time.perf_counter() - t0
    emit(
        phase="raw",
        s=round(raw, 3),
        gib_s=round(chunk_bytes / GIB / raw, 2),
        note="plain reads, may be page cache",
    )

    n = a.chunks * CHUNK
    capacity = -(-(n + a.extra) // 256) * 256
    fulls = {}
    for name, shape, ax, k in spec:
        shp = list(shape)
        shp[ax] = capacity
        fulls[name] = mx.zeros(tuple(shp), dtype=dt[k])
    nbytes = sum(int(x.nbytes) for x in fulls.values())
    t0 = time.perf_counter()
    longest = 0.0
    for x in fulls.values():
        t1 = time.perf_counter()
        mx.eval(x)
        longest = max(longest, time.perf_counter() - t1)
    zero = time.perf_counter() - t0
    emit(
        phase="zero",
        s=round(zero, 3),
        gib=round(nbytes / GIB, 2),
        gib_s=round(nbytes / GIB / zero, 2),
        longest_eval_ms=round(longest * 1000),
    )

    pieces = []
    t0 = time.perf_counter()
    longest = 0.0
    for p in paths:
        t1 = time.perf_counter()
        d = mx.load(str(p), format="safetensors")
        mx.eval(list(d.values()))
        longest = max(longest, time.perf_counter() - t1)
        pieces.append(d)
    load = time.perf_counter() - t0
    emit(
        phase="load",
        s=round(load, 3),
        gib_s=round(chunk_bytes / GIB / load, 2),
        longest_chunk_ms=round(longest * 1000),
    )

    offsets = {name: 0 for name, *_ in spec}
    t0 = time.perf_counter()
    longest = 0.0
    for d in pieces:
        t1 = time.perf_counter()
        for name, _s, ax, _k in spec:
            idx = [slice(None)] * fulls[name].ndim
            idx[ax] = slice(offsets[name], offsets[name] + CHUNK)
            fulls[name][tuple(idx)] = d[name]
            offsets[name] += CHUNK
        mx.eval(list(fulls.values()))
        longest = max(longest, time.perf_counter() - t1)
    copy = time.perf_counter() - t0
    emit(
        phase="copy",
        s=round(copy, 3),
        gib_s=round(chunk_bytes / GIB / copy, 2),
        longest_chunk_ms=round(longest * 1000),
        note="in-memory pieces into padded arrays, one eval per chunk over all 44 arrays",
    )
    del pieces, fulls
    mx.clear_cache()
    shutil.rmtree(root, ignore_errors=True)
    out.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
