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


def _first_cache_difference(step: int, rows_a: list, rows_b: list) -> tuple | None:
    """The first (step, row, layer, tensor) whose cached keys / values differ between two batches (None: all equal). The K / V of layer i
    are computed from the input of layer i, so the first differing layer is where the two forwards first part (the layer before it, or
    its own attention input)."""
    import mlx.core as mx

    for i, (ra, rb) in enumerate(zip(rows_a, rows_b, strict=True)):
        for layer, (ca, cb) in enumerate(zip(ra.cache, rb.cache, strict=True)):
            for name in ("keys", "values"):
                a, b = getattr(ca, name, None), getattr(cb, name, None)
                if a is None or b is None:
                    continue
                n = min(int(getattr(ca, "offset", a.shape[2])), a.shape[2])
                if not bool(mx.array_equal(a[..., :n, :], b[..., :n, :])):
                    return (step, i, layer, name)
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="1,2,4,8")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--serial", action="store_true")
    ap.add_argument("--cprofile", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument(
        "--dense",
        action="store_true",
        help="time the dense layer (one forward for every row) instead of the generic layer",
    )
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
            first = None  # (step, layer, "keys"|"values") of the first cache that differs: K/V of layer i come from the input of layer i
            for step in range(8):
                tok = mx.array([(5 * step + 13 * i) % vocab + 1 for i in range(r)])
                x, y = la.forward([1] * r, tok), lb.forward([1] * r, tok)
                mx.eval(x, y, *la.arrays(), *lb.arrays())
                same = same and bool(mx.array_equal(x, y))
                if first is None:
                    first = _first_cache_difference(step, ra, rb)
                la.commit([1] * r)
                lb.commit([1] * r)
            print(f"rows={r} lockstep == serial bit-equal: {same}", flush=True)
            result.setdefault("check", {})[r] = same
            if not same:
                print(
                    f"rows={r} FIRST DIFFERENCE (step, row, layer, tensor): {first}",
                    flush=True,
                )
                result.setdefault("first_difference", {})[r] = first
            del la, lb, ra, rb
        rows = make_rows(r)
        if a.dense:
            from yunshu_engine.round_driver import dense as dense_layer

            batch = dense_layer.DenseBatch(lm)
        else:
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
    from yunshu_engine.kernels import layer_rows

    result["layer_rows"] = dict(layer_rows.STATS)
    print("layer_rows", result["layer_rows"], flush=True)
    print("lockstep", result["lockstep"], flush=True)
    from yunshu_engine import engagement

    result["engaged"] = {
        k: v
        for k, v in engagement.snapshot().items()
        if k.startswith(("moe_rows", "layer_rows")) or k.endswith("_native_rows")
    }
    print("engaged", result["engaged"], flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
    if a.check:
        wanted = [int(x) for x in a.rows.split(",") if int(x) > 1]
        checked = result.get("check", {})
        if (
            any(r not in checked for r in wanted)
            or not all(checked.values())
            or not wanted
        ):
            print(
                "CHECK FAILED: a lockstep / serial comparison is unequal or missing",
                flush=True,
            )
            return 1
    print("complete: true")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
