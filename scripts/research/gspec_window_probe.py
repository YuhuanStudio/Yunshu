"""Window (T=2,4) vs T=1 bitwise logits on a generic-family checkpoint, stock upstream forward, teacher forced.
Usage: gspec_window_probe.py MODEL_DIR [--fix] out=FILE   (--fix: window_rows installed, windows run inside window())"""

import contextlib
import json
import statistics
import sys
import time
from pathlib import Path

import mlx.core as mx

N_NEW = 48
TEXT = (
    "The harbour town kept a ledger of tides, boats, weather and the names of every ship that passed. "
    "In the winter of that year the keeper of the light, an old woman named Maren, climbed the stairs each evening and "
)


def load(path):
    if path.startswith("tiny:"):
        import gspec_tiny

        return gspec_tiny.build(path[5:])
    try:
        from mlx_vlm.utils import load as vload

        model, proc = vload(path)
        lm = getattr(model, "language_model", model)
        return lm, getattr(proc, "tokenizer", proc), "mlx_vlm"
    except Exception as e:  # noqa: BLE001
        print("mlx_vlm load failed:", repr(e)[:200], flush=True)
        try:  # the engine's own loader (declared hooks, per-layer quantisation) for checkpoints mlx_vlm.load rejects
            from transformers import AutoTokenizer

            from yunshu_engine.engine import Engine

            eng = Engine.__new__(Engine)
            model = eng._load_vision_model(path)
            return (
                getattr(model, "language_model", model),
                AutoTokenizer.from_pretrained(path),
                "engine",
            )
        except Exception as e2:  # noqa: BLE001
            print("engine load failed:", repr(e2)[:300], flush=True)
        from mlx_lm.utils import load as lload

        model, tok = lload(path)
        return model, tok, "mlx_lm"


def new_cache(lm):
    if hasattr(lm, "make_cache"):
        return lm.make_cache()
    from mlx_lm.models.cache import make_prompt_cache

    return make_prompt_cache(lm)


def main(path, out, fix=False):
    lm, tok, via = load(path)
    scope = contextlib.nullcontext
    if fix:
        from yunshu_engine.kernels import hc_rows, window_rows, window_ssm

        hc_rows.install()
        window_rows.install()
        print(
            "window_rows marked",
            window_rows.mark(lm),
            "window_ssm",
            window_ssm.mark(lm),
            flush=True,
        )
        scope = window_rows.window
    lg = lambda o: o.logits if hasattr(o, "logits") else o  # noqa: E731
    ids = tok.encode(TEXT)[:300]
    res = {"model": path, "via": via, "fix": fix, "windows": {}}
    cache = new_cache(lm)
    l = lg(lm(mx.array(ids)[None], cache=cache))[0, -1].astype(mx.float32)
    mx.eval(l)
    seq, L1, ms1 = [], [], []
    for _ in range(N_NEW):
        t = int(mx.argmax(l))
        seq.append(t)
        s = time.perf_counter()
        l = lg(lm(mx.array([[t]]), cache=cache))[0, -1].astype(mx.float32)
        mx.eval(l)
        ms1.append((time.perf_counter() - s) * 1e3)
        L1.append(l)
    L1 = mx.stack(L1)
    mx.eval(L1)
    res["ms_T1"] = statistics.median(ms1[4:])
    for k in (2, 4):
        cache = new_cache(lm)
        mx.eval(lg(lm(mx.array(ids)[None], cache=cache))[0, -1])
        eq = tot = flips = 0
        mad = 0.0
        ms = []
        i = 0
        while i + k <= N_NEW:
            s = time.perf_counter()
            with scope():
                W = lg(lm(mx.array([seq[i : i + k]]), cache=cache))[0].astype(
                    mx.float32
                )
                mx.eval(W)
            ms.append((time.perf_counter() - s) * 1e3)
            for j in range(k):
                tot += 1
                eq += int(bool(mx.array_equal(W[j], L1[i + j])))
                flips += int(int(mx.argmax(W[j])) != int(mx.argmax(L1[i + j])))
                mad = max(mad, float(mx.max(mx.abs(W[j] - L1[i + j]))))
            i += k
        res["windows"][k] = {
            "positions": tot,
            "bitwise_equal": eq,
            "top1_flips": flips,
            "max_abs": mad,
            "ms_window_median": statistics.median(ms[1:] or ms),
        }
        print(
            path.rsplit("/", 1)[-1],
            k,
            res["windows"][k],
            "T1 ms",
            res["ms_T1"],
            flush=True,
        )
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(
        sys.argv[1],
        next(a[4:] for a in sys.argv if a.startswith("out=")),
        "--fix" in sys.argv,
    )
