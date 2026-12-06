"""QSA block-selection kernel variants on captured real decode scores (run only through gpuq).

``long_decode_split.py ... dump`` saves each layer's raw fp32 scores (``[layers, heads, blocks]``) and complete counts of
real 1-row decode steps at long context. Here the layers' selections are chained (layer i waits for layer i-1's picks, as
decode does: independent selections overlap on different GPU cores and hide the single-threadgroup kernel's latency) and
timed per layer; every variant's picks must equal the shipped kernel's, layer by layer, or the run exits nonzero.
"""

import argparse
import json
import statistics
import sys
import time

TOPK = 512
DIVISOR = 128**0.5


def per_layer_us(samples: list, layers: int) -> float:
    """Median of ``samples`` (seconds of one chained evaluation) per layer, in microseconds."""
    return round(statistics.median(samples) / layers * 1e6, 1)


def chain_time(select, raws, complete, reps: int, mx) -> float:
    """Seconds samples of the chained evaluation of ``select`` over every layer."""
    out = []
    for _ in range(reps):
        t = time.perf_counter()
        prev = None
        for raw, comp in zip(raws, complete, strict=True):
            if prev is not None:
                raw = raw + (prev[0, 0, 0] * 0).astype(raw.dtype)
            prev = select(raw, comp)
        mx.eval(prev)
        out.append(time.perf_counter() - t)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--npz", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--variants", default="")
    args = ap.parse_args()
    sys.path.insert(0, args.src + "/python")
    import mlx.core as mx
    import numpy as np

    from yunshu_engine.arch.qwen4.kernels import qsa_fused_select as fs
    import qsa_select_variants as sv

    data = np.load(args.npz)
    raws = [mx.array(r)[None, :, None, :] for r in data["raw"]]  # [1, heads, 1, blocks]
    complete = [mx.array([[int(c)]], dtype=mx.int32) for c in data["complete"]]
    mx.eval(raws, complete)
    base = lambda raw, comp: fs.select_blocks(raw, comp, TOPK, DIVISOR)  # noqa: E731
    variants = {"shipped": base}
    for name, fn in sv.VARIANTS.items():
        if not args.variants or name in args.variants.split(","):
            variants[name] = lambda raw, comp, fn=fn: fn(raw, comp, TOPK, DIVISOR)
    variants["noop"] = lambda raw, comp: (
        mx.zeros((1, 1, TOPK), dtype=mx.int32)
        + comp.astype(mx.int32).reshape(1, 1, 1) * 0
    )
    want = [base(r, c) for r, c in zip(raws, complete, strict=True)]
    mx.eval(want)
    res = {"blocks": int(raws[0].shape[-1]), "layers": len(raws)}
    failed = False
    for name, fn in variants.items():
        if name != "noop":
            got = [fn(r, c) for r, c in zip(raws, complete, strict=True)]
            mx.eval(got)
            same = all(
                bool(mx.array_equal(a, b).item())
                for a, b in zip(got, want, strict=True)
            )
            res[f"{name}_equal"] = same
            if not same:
                failed = True
                print("MISMATCH", name, file=sys.stderr)
                continue
        chain_time(fn, raws, complete, 2, mx)
        res[f"{name}_us_per_layer"] = per_layer_us(
            chain_time(fn, raws, complete, args.reps, mx), len(raws)
        )
        print(name, res[f"{name}_us_per_layer"], flush=True)
    with open(args.out, "w") as handle:
        json.dump(res, handle, indent=1)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
