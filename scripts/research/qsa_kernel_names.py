"""Names and counts of the Metal kernels one qsa_rows call (one full-attention layer, N rows) dispatches (GPU; gpuq, with the interposer).

    DYLD_INSERT_LIBRARIES=.../libmetalrt_trace6.dylib python qsa_kernel_names.py --src WT --model DIR --rows 4 --out J.json
The first call after warm-up is captured and replayed with timestamps (the generation is meaningless afterwards: the script exits)."""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import json
import os
import sys
from pathlib import Path

CODE = "Write a complete Python module that implements a thread-safe LRU cache with type hints, docstrings and unit tests. Do not stop early."


async def main(a) -> int:
    sys.path.insert(0, str(Path(a.src) / "python"))
    import mlx.core as mx

    from yunshu_engine import settings
    from yunshu_engine.arch.qwen4 import flashnext as fn
    from yunshu_engine.engine import Engine
    from yunshu_engine.types import EngineConfig

    lib = ctypes.CDLL(os.environ["DYLD_INSERT_LIBRARIES"].split(":")[0])
    lib.metalrt_cap_end.restype = ctypes.c_int
    lib.metalrt_profile.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.metalrt_profile.restype = ctypes.c_int
    settings.set_override("YUNSHU_DRAFT", "off")
    settings.set_override("YUNSHU_APC_MEMORY_GB", 1.0)
    settings.set_override("YUNSHU_APC_DISK", False)
    engine = Engine(a.model, EngineConfig(prefill_step_size=2048))
    await engine.start()
    st = {"n": 0, "done": False}
    orig = fn.qsa_rows

    def wrapped(*args, **kw):
        st["n"] += 1
        if st["n"] != 10 * 60 or st["done"]:
            return orig(*args, **kw)
        mx.eval([x for x in args if isinstance(x, mx.array)])
        mx.synchronize()
        lib.metalrt_cap_begin()
        r = orig(*args, **kw)
        mx.eval(r)
        mx.synchronize()
        count = lib.metalrt_cap_end()
        buf = ctypes.create_string_buffer(1 << 17)
        n = lib.metalrt_profile(80, buf, 1 << 17)
        Path(a.out).write_text(
            json.dumps(
                {"rows": a.rows, "dispatches": count, "profile": buf.raw[:n].decode()}
            )
        )
        print("CAPTURED", count, flush=True)
        os._exit(0)

    fn.qsa_rows = wrapped

    async def one():
        async for _ in engine.generate_stream(
            messages=[{"role": "user", "content": CODE}],
            max_tokens=200,
            temperature=0,
            enable_thinking=False,
        ):
            pass

    await asyncio.gather(*(one() for _ in range(a.rows)))
    print("FAIL: capture point never reached", file=sys.stderr)
    return 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", type=int, default=4)
    ap.add_argument("--out", required=True)
    sys.exit(asyncio.run(main(ap.parse_args())))
