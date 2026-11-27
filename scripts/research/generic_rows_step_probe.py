"""Where does a generic-layer decode step go when R rows decode together? (MODM-B, MS-047 / MS-049)

Loads a model through the engine's own loader, prefills R rows (``--ctx`` tokens each), then times ``GenericBatch.forward``
steps per row count: ``build`` = Python time to build the lazy graph (the rows' upstream forwards in lockstep), ``eval`` =
wall time of ``mx.eval`` of the logits and caches after it (encode + GPU). ``--serial`` makes every step run one upstream
call per row (lockstep refused) as the pre-lockstep layer did; ``--cprofile`` prints the top Python functions of each
row count's build phase; ``--check`` also runs a lockstep batch and a serial batch from identical caches and compares
their logits bit for bit. Run through gpuq only.

usage: generic_rows_step_probe.py --model DIR [--rows 1,2,4,8] [--ctx 512] [--steps 24] [--serial] [--cprofile] [--check] [--out F]
"""

from __future__ import annotations

import argparse
import cProfile
import json
import pstats
import statistics
import time
from types import SimpleNamespace


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="1,2,4,8")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--cprofile", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine.engine import Engine as VLMEngine
    from yunshu_engine.kernels import row_lockstep
    from yunshu_engine.round_driver import generic

    engine = VLMEngine(a.model)
    engine.load()
    lm = engine._model.language_model
    vocab = generic._probe_vocab(lm)
    result: dict = {"model": a.model, "ctx": a.ctx, "serial": a.serial, "rows": {}}

    def make_rows(r: int) -> list:
        rows = []
        for i in range(r):
            cache = generic.new_cache(lm)
            ids = (mx.arange(a.ctx, dtype=mx.int32) * (i + 3) + i) % vocab + 1
            for name in generic.STATE_ATTRS:
                if hasattr(lm, name):
                    setattr(lm, name, None)
            for s in range(0, a.ctx, 256):
                lm(ids[None, s : s + 256], cache=cache)
            mx.eval(*generic.cache_arrays(cache))
            st = generic.RowState()
            for name in generic.STATE_ATTRS:
                if hasattr(lm, name):
                    st.saved[name] = getattr(lm, name)
            st.rope_deltas = getattr(lm, "_rope_deltas", None)
            rows.append(SimpleNamespace(cache=cache, state=st, n=a.ctx))
        return rows

    def serial(batch: generic.GenericBatch) -> generic.GenericBatch:
        batch._lockstep_rows = lambda lens, hidden: ([], {"probe_serial": len(lens)})  # type: ignore[method-assign]
        return batch

    for r in [int(x) for x in a.rows.split(",")]:
        if a.check and r > 1:
            ra, rb = make_rows(r), make_rows(r)
            la, lb = generic.GenericBatch(lm), serial(generic.GenericBatch(lm))
            la.join(ra)
            lb.join(rb)
            same = True
            for step in range(8):
                tok = mx.array([(5 * step + 13 * i) % vocab + 1 for i in range(r)])
                x, y = la.forward([1] * r, tok), lb.forward([1] * r, tok)
                mx.eval(x, y, *la.arrays(), *lb.arrays())
                same = same and bool(mx.array_equal(x, y))
                la.commit([1] * r)
                lb.commit([1] * r)
            print(f"rows={r} lockstep == serial bit-equal: {same}", flush=True)
            result.setdefault("check", {})[r] = same
            del la, lb, ra, rb
        rows = make_rows(r)
        batch = generic.GenericBatch(lm)
        if a.serial:
            serial(batch)
        batch.join(rows)
        build, ev = [], []
        prof = cProfile.Profile() if a.cprofile else None
        for step in range(a.steps + 4):
            tok = mx.array([(7 * step + 11 * i) % vocab + 1 for i in range(r)])
            t0 = time.perf_counter()
            if prof is not None and step >= 4:
                prof.enable()
            logits = batch.forward([1] * r, tok)
            if prof is not None and step >= 4:
                prof.disable()
            t1 = time.perf_counter()
            mx.eval(logits, *batch.arrays())
            t2 = time.perf_counter()
            batch.commit([1] * r)
            if step >= 4:
                build.append(t1 - t0)
                ev.append(t2 - t1)
        res = {
            "build_ms": 1e3 * statistics.median(build),
            "eval_ms": 1e3 * statistics.median(ev),
            "step_ms": 1e3
            * statistics.median(b + e for b, e in zip(build, ev, strict=True)),
        }
        result["rows"][r] = res
        print(f"rows={r} {json.dumps(res)}", flush=True)
        if prof is not None:
            pstats.Stats(prof).sort_stats("tottime").print_stats(14)
        del batch, rows
        mx.clear_cache()
    result["lockstep"] = dict(row_lockstep.STATS)
    print("lockstep", result["lockstep"], flush=True)
    from yunshu_engine import engagement

    result["engaged"] = {
        k: v for k, v in engagement.snapshot().items() if k.startswith("moe_rows")
    }
    print("engaged", result["engaged"], flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
    print("complete: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
