#!/usr/bin/env python3
"""Bounded SSD APC reader roofline; never run beside a gpuq job.

Creates eight 512 MiB safetensors-shaped files (4 GiB total) on the selected volume,
then removes them even on interruption. F_NOCACHE applies to every timed read.
Run with PYTHONPATH=python; no MLX import and no production request.
"""

from __future__ import annotations

import argparse
import builtins
import concurrent.futures
import contextlib
import fcntl
import json
import os
import struct
import tempfile
import time
from pathlib import Path

from yunshu_engine import apc_chunks, apc_prefetch
from yunshu_verify import paths


class BudgetExpiredError(Exception):
    pass


def check_idle(queue: Path) -> None:
    for path in (queue / "jobs").glob("*.json"):
        try:
            job = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        if job.get("status") == "running":
            raise RuntimeError(f"gpuq job running: {job['id']}; timing refused")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--volume", type=Path, default=paths.MODELS_PRIMARY.parent)
    parser.add_argument(
        "--gpuq",
        type=Path,
        default=Path(os.environ.get("GPUQ_DIR", paths.GPUQ_DIR_DEFAULT)),
    )
    parser.add_argument("--seconds", type=float, default=180)
    parser.add_argument("--product-only", action="store_true")
    args = parser.parse_args()
    if not hasattr(fcntl, "F_NOCACHE"):
        parser.error("F_NOCACHE required (macOS)")
    if not (args.gpuq / "jobs").is_dir():
        parser.error("gpuq jobs directory required")
    check_idle(args.gpuq)
    deadline = time.perf_counter() + min(180, max(1, args.seconds))

    def check_budget():
        if time.perf_counter() >= deadline:
            raise BudgetExpiredError

    real_open = builtins.open

    def cold_open(*a, **kw):
        reading = "r" in (a[1] if len(a) > 1 else kw.get("mode", "r"))
        if reading:
            # BufferedReader can issue unaligned readahead that Darwin serves from cache.
            kw["buffering"] = 0
        f = real_open(*a, **kw)
        if reading:
            fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
            fcntl.fcntl(f.fileno(), getattr(fcntl, "F_GLOBAL_NOCACHE", 55), 1)
        return f

    def read(path, block):
        buffer = bytearray(block)
        total = 0
        with cold_open(path, "rb", buffering=0) as f:
            while True:
                check_budget()
                n = f.readinto(buffer)
                if not n:
                    return total
                total += n

    # Resident probing must not turn the cold product row into a page-cache measurement.
    def not_resident(path):
        check_budget()
        return False

    try:
        with tempfile.TemporaryDirectory(
            prefix="apc-roofline-", dir=args.volume
        ) as tmp:
            import xxhash

            block = os.urandom(1 << 20)
            h = xxhash.xxh3_128()
            for _ in range(512):
                h.update(block)
            header = json.dumps(
                {
                    "k": {
                        "dtype": "U8",
                        "shape": [512 << 20],
                        "data_offsets": [0, 512 << 20],
                    },
                    "__metadata__": {apc_chunks.DATA_HASH: h.hexdigest()},
                }
            ).encode()
            # Unaligned I/O can fall back to cached reads on Darwin despite F_NOCACHE.
            # Align payload writes/reads so the cold product row cannot reuse those pages.
            header += b" " * (-(8 + len(header)) % 4096)
            files = [Path(tmp) / f"exact_{i}.safetensors" for i in range(8)]
            for path in files:
                with real_open(path, "wb", buffering=0) as f:
                    fcntl.fcntl(f.fileno(), fcntl.F_NOCACHE, 1)
                    fcntl.fcntl(f.fileno(), getattr(fcntl, "F_GLOBAL_NOCACHE", 55), 1)
                    f.write(struct.pack("<Q", len(header)))
                    f.write(header)
                    for _ in range(512):
                        check_budget()
                        f.write(block)
                    os.fsync(f.fileno())
            print("reader,threads,block_MiB,MiB_s", flush=True)
            for threads in () if args.product_only else (1, 2, 4, 8):
                for mib in (1, 4, 16):
                    check_idle(args.gpuq)
                    check_budget()
                    start = time.perf_counter()
                    with concurrent.futures.ThreadPoolExecutor(threads) as pool:
                        n = sum(pool.map(lambda p: read(p, mib << 20), files))
                    print(
                        f"readinto,{threads},{mib},{n / (1 << 20) / (time.perf_counter() - start):.1f}",
                        flush=True,
                    )
            if not args.product_only:
                check_idle(args.gpuq)
                check_budget()
                start = time.perf_counter()
                # The old product warms sequentially, then verifies in a second pass with
                # allocating 16 MiB reads (checkpoint hash path at integ-1222).
                for path in files:
                    read(path, 16 << 20)
                    with cold_open(path, "rb") as f:
                        (hlen,) = struct.unpack("<Q", f.read(8))
                        meta = json.loads(f.read(hlen))["__metadata__"]
                        digest = xxhash.xxh3_128()
                        while chunk := f.read(16 << 20):
                            check_budget()
                            digest.update(chunk)
                        assert digest.hexdigest() == meta[apc_chunks.DATA_HASH]
                print(
                    f"legacy+hash,1,16,{sum(p.stat().st_size for p in files) / (1 << 20) / (time.perf_counter() - start):.1f}",
                    flush=True,
                )
            check_idle(args.gpuq)
            check_budget()
            start = time.perf_counter()
            # Product verification reads the payload once, warming the cache as it hashes.
            with contextlib.ExitStack() as stack:
                from unittest.mock import patch

                stack.enter_context(patch("builtins.open", cold_open))
                stack.enter_context(
                    patch.object(apc_prefetch, "looks_resident", not_resident)
                )
                reader = apc_prefetch.DiskPrefetcher(lambda p, st: None)
                try:
                    n = reader._run(tuple(files))
                finally:
                    reader.shutdown()
            print(
                f"product+hash,{apc_prefetch.READERS},{apc_prefetch.READ_BLOCK >> 20},{n / (1 << 20) / (time.perf_counter() - start):.1f}",
                flush=True,
            )
        print(
            f"wall_seconds={time.perf_counter() - (deadline - min(180, max(1, args.seconds))):.2f}; temporary files removed",
            flush=True,
        )
    except BudgetExpiredError:
        print("Budget exhausted; partial table, temporary files removed.", flush=True)


if __name__ == "__main__":
    main()
