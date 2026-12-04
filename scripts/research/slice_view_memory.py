"""Does an evaluated axis-2 slice of a KV-shaped buffer share its memory (a view) or copy it? (one process, via gpuq)

    slice_view_memory.py --out F.json [--cap 65536] [--n 60000]

A [1, 2, cap, 256] bf16 buffer is materialized; ``buf[:, :, :n, :]`` is evaluated and the active memory change read (a view adds about nothing, a copy adds the slice's
bytes); then the original name is dropped and the view's memory is read again (a view keeps the whole buffer alive); then ``mx.contiguous`` of the view (the detach APC makes)
is evaluated for the copy's size. Exits 1 when the slice is a copy.
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--cap", type=int, default=65536)
    ap.add_argument("--n", type=int, default=60000)
    a = ap.parse_args()
    import mlx.core as mx

    def active():
        mx.clear_cache()
        return mx.get_active_memory()

    buf = mx.random.normal((1, 2, a.cap, 256)).astype(mx.bfloat16)
    mx.eval(buf)
    size = buf.nbytes
    base = active()
    view = buf[:, :, : a.n, :]
    mx.eval(view)
    after_view = active()
    del buf
    after_drop = active()
    copy = mx.contiguous(view)
    mx.eval(copy)
    after_copy = active()
    res = {
        "buffer_mib": round(size / 2**20, 1),
        "slice_mib": round(view.nbytes / 2**20, 1),
        "view_adds_mib": round((after_view - base) / 2**20, 1),
        "after_dropping_the_original_mib": round((after_drop - base) / 2**20, 1),
        "contiguous_copy_adds_mib": round((after_copy - after_drop) / 2**20, 1),
        "complete": True,
    }
    res["slice_is_a_view"] = res["view_adds_mib"] < 0.1 * res["slice_mib"]
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res), flush=True)
    return 0 if res["slice_is_a_view"] else 1


if __name__ == "__main__":
    sys.exit(main())
