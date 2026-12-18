"""Chunked-restore build on the REAL production array layout (SPEC-58b): 11 attention layers x (K, V (1,2,N,256) bf16, an index
array (1,N,128) bf16 and a token array (1,N) int32) = 44 per-token arrays, 16384-token chunks, as read from a production
checkpoint header. Writes ``--chunks`` synthetic chunk files (a few distinct random contents cycled), then calls
``SpillDiskStore._chunked_arrays`` on a real store and reports build time, longest eval, MLX-thread wall time, peak
memory and bit identity against the chunks. Run through gpuq (it uses the GPU); ``--dir`` must exist on an external disk.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import time
from pathlib import Path

CHUNK = 16384
LAYERS = 11
DISTINCT = 7


def save_chunk(mx, path, arrays) -> None:
    """mx.save_safetensors appends ".safetensors" to a path with another suffix: save under a temporary name, then rename."""
    tmp = path.with_name(path.name + ".tmp")
    mx.save_safetensors(str(tmp), arrays)
    path.unlink(missing_ok=True)
    tmp.with_name(tmp.name + ".safetensors").rename(path)


def uncache(path: Path) -> None:
    """Rewrite a file with F_NOCACHE (its pages are not kept in the page cache) and fsync: the next read comes from the SSD."""
    import fcntl
    import os

    data = path.read_bytes()
    tmp = path.with_name(path.name + ".nc")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
    try:
        fcntl.fcntl(fd, fcntl.F_NOCACHE, 1)
        view = memoryview(data)
        done = 0
        while done < len(view):
            done += os.write(fd, view[done : done + (64 << 20)])
        os.fsync(fd)
    finally:
        os.close(fd)
    del data, view
    os.replace(tmp, path)


def layout(layers: int):
    out = []
    for i in range(layers):
        out += [
            (f"c{i}_t0", (1, 2, CHUNK, 256), 2, "bf16"),
            (f"c{i}_t1", (1, 2, CHUNK, 256), 2, "bf16"),
            (f"c{i}_t2", (1, CHUNK, 128), 1, "bf16"),
            (f"c{i}_t3", (1, CHUNK), 1, "i32"),
        ]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--chunks", type=int, default=50)
    ap.add_argument("--tail", type=int, default=1000)
    ap.add_argument("--extra", type=int, default=4096)
    ap.add_argument("--layers", type=int, default=LAYERS)
    ap.add_argument("--dir", required=True)
    ap.add_argument(
        "--cold",
        action="store_true",
        help="rewrite the chunk files with F_NOCACHE so the restore reads them from the SSD (cold); default is warm (page cache)",
    )
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(name)s %(message)s")
    root = Path(a.dir) / f"layout-probe-{time.time_ns()}"
    root.mkdir(parents=True)
    base_root = root

    import mlx.core as mx

    from yunshu_engine import apc_chunks
    from yunshu_engine.apc_manager import SpillDiskStore

    store = SpillDiskStore(root, namespace="ns", num_workers=1)
    root = store.dir
    spec = layout(a.layers)
    dt = {"bf16": mx.bfloat16, "i32": mx.int32}

    def make(name, shape, ax, kind, seed, width):
        shp = list(shape)
        shp[ax] = width
        x = mx.random.normal(tuple(shp), key=mx.random.key(seed))
        return (x * 100).astype(dt[kind]) if kind == "i32" else x.astype(dt[kind])

    # DISTINCT source contents per array, cycled over the chunks (position errors show up as mismatches)
    srcs = [
        {
            n: make(n, s, ax, k, 1000 * v + j, CHUNK)
            for j, (n, s, ax, k) in enumerate(spec)
        }
        for v in range(DISTINCT)
    ]
    mx.eval([x for d in srcs for x in d.values()])
    ids = []
    for c in range(a.chunks):
        cid = f"{c:032x}"
        ids.append(cid)
        save_chunk(mx, apc_chunks.chunk_path(root, cid), srcs[c % DISTINCT])
    if a.cold:
        for c in range(a.chunks):
            uncache(apc_chunks.chunk_path(root, ids[c]))
    n = a.chunks * CHUNK + a.tail
    tail = {
        n_: make(n_, s, ax, k, 7 + j, a.tail) for j, (n_, s, ax, k) in enumerate(spec)
    }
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
    arrays = dict(tail)
    metadata = {}
    info = {"ids": ids, "axes": axes, "n": n}
    mx.reset_peak_memory()
    t0 = time.perf_counter()
    logical = store._chunked_arrays(
        root / "ckpt", entries, arrays, info, metadata, min_capacity=n + a.extra
    )
    mx.synchronize()
    wall = time.perf_counter() - t0
    if logical is None:
        raise SystemExit("_chunked_arrays returned None")
    peak = mx.get_peak_memory() / (1 << 30)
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
    print(
        json.dumps(
            dict(
                tokens=n,
                arrays=len(spec),
                chunks=a.chunks,
                wall_s=round(wall, 3),
                cold=a.cold,
                peak_gib=round(peak, 2),
                identical=same,
            )
        ),
        flush=True,
    )
    shutil.rmtree(base_root, ignore_errors=True)
    return 0 if same else 1


if __name__ == "__main__":
    raise SystemExit(main())
