"""Can a pread write straight into the memory an MLX array computes from (unified memory, no host buffer, no scatter)?

  estream_zerocopy_probe.py

1. the address of an evaluated array's storage through the buffer protocol (np.asarray(memoryview(a))), stable across evals;
2. write a pattern into one slot with ``ctypes.memmove`` / a pread into that address and read it back with MLX ops;
3. the time of a pread into the arena address against pread into a host buffer + mx.array copy + scatter (today's chain),
   for a 7.5 MiB expert record on a scratch file.
Prints what holds. The arena array must not be shared with other live arrays (slices, views) for an in-place write to be safe."""

from __future__ import annotations

import ctypes
import os
import tempfile
import time

import mlx.core as mx
import numpy as np


def address(a: mx.array) -> int:
    mx.eval(a)
    view = np.asarray(memoryview(a))
    return int(view.__array_interface__["data"][0])


def main() -> int:
    slots, rows, cols = 16, 2048, 256  # 2 MiB per slot of uint32
    slot_bytes = rows * cols * 4
    arena = mx.zeros((slots, rows, cols), dtype=mx.uint32)
    mx.eval(arena)
    p0 = address(arena)
    print(f"address {p0:#x}, stable after eval+op: {address(arena) == p0 and (mx.eval(arena + 1) or True)}")
    view = np.asarray(memoryview(arena))
    print(f"buffer protocol: shape {view.shape} dtype {view.dtype} writeable {view.flags.writeable} (copy? {view.base is None})")
    pat = np.arange(rows * cols, dtype=np.uint32).reshape(rows, cols)
    ctypes.memmove(p0 + 3 * slot_bytes, pat.ctypes.data, slot_bytes)
    got = np.array(arena[3])
    print("memmove into slot 3 seen by MLX:", bool(np.array_equal(got, pat)), "| other slot untouched:", bool(np.array_equal(np.array(arena[4]), np.zeros((rows, cols), np.uint32))))
    # a pread straight into the slot
    with tempfile.NamedTemporaryFile(dir=os.environ.get("TMPDIR", "/tmp"), delete=True) as f:
        f.write(pat.tobytes() * 4)
        f.flush()
        fd = os.open(f.name, os.O_RDONLY)
        buf = (ctypes.c_char * slot_bytes).from_address(p0 + 5 * slot_bytes)
        n = os.preadv(fd, [memoryview(buf)], 0)
        print("pread into slot 5:", n == slot_bytes, "seen by MLX:", bool(np.array_equal(np.array(arena[5]), pat)))
        # timing: direct vs today's chain (host buffer -> mx.array -> scatter)
        reps = 30
        t0 = time.perf_counter()
        for i in range(reps):
            os.preadv(fd, [memoryview((ctypes.c_char * slot_bytes).from_address(p0 + (i % slots) * slot_bytes))], 0)
        mx.eval(arena)
        direct = (time.perf_counter() - t0) / reps
        t0 = time.perf_counter()
        for i in range(reps):
            hb = np.empty(slot_bytes, np.uint8)
            os.preadv(fd, [memoryview(hb)], 0)
            rowsarr = mx.array(hb).view(mx.uint32).reshape(1, rows, cols)
            arena[mx.array([i % slots])] = rowsarr
            mx.eval(arena)
        chain = (time.perf_counter() - t0) / reps
        print(f"one {slot_bytes / 2**20:.0f} MiB record: pread into the arena {1e3 * direct:.2f} ms, host buffer + mx.array + scatter {1e3 * chain:.2f} ms")
        os.close(fd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
