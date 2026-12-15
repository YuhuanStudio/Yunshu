"""Does a generic-layer row decode the same bits alone and beside other rows? (MODM-B, mRoPE-state swap, MS-047)

Loads a model through the engine's own loader, prefills rows of different lengths on single-row caches, then decodes each row
alone (``GenericBatch`` of one row) and together with the others (lockstep for the plain rows, a serial call for a window
row) from identical caches, and compares every row's logits bit for bit at every step. Run through gpuq only.

usage: generic_rows_identity_probe.py --model DIR [--rows 2,4] [--ctx 300] [--steps 6] [--out F]
"""

from __future__ import annotations

import argparse
import json
from types import SimpleNamespace


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--rows", default="2,4")
    ap.add_argument("--ctx", type=int, default=300)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    import mlx.core as mx

    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import row_lockstep
    from yunshu_engine.round_driver import generic

    engine = Engine(a.model)
    engine.load()
    lm = engine._model.language_model
    vocab = generic._probe_vocab(lm)

    def make_row(i: int):
        cache = generic.new_cache(lm)
        n = a.ctx + 29 * i
        ids = (mx.arange(n, dtype=mx.int32) * (i + 3) + i) % vocab + 1
        for name in generic.STATE_ATTRS:
            if hasattr(lm, name):
                setattr(lm, name, None)
        for s in range(0, n, 256):
            lm(ids[None, s : s + 256], cache=cache)
        mx.eval(*generic.cache_arrays(cache))
        st = generic.RowState()
        for name in generic.STATE_ATTRS:
            if hasattr(lm, name):
                st.saved[name] = getattr(lm, name)
        st.rope_deltas = getattr(lm, "_rope_deltas", None)
        return SimpleNamespace(cache=cache, state=st, n=n)

    def tokens_of(step: int, i: int, n: int) -> list[int]:
        return [(7 * step + 11 * i + j) % vocab + 1 for j in range(n)]

    def run(ids: list[int], lens: list[int]) -> list[list[mx.array]]:
        """Per row, the logits of each step."""
        batch = generic.GenericBatch(lm)
        batch.join([make_row(i) for i in ids])
        out: list[list[mx.array]] = [[] for _ in ids]
        for step in range(a.steps):
            toks = mx.array(
                [
                    t
                    for i, n in zip(ids, lens, strict=True)
                    for t in tokens_of(step, i, n)
                ]
            )
            logits = batch.forward(lens, toks)
            mx.eval(logits, *batch.arrays())
            at = 0
            for k, n in enumerate(lens):
                out[k].append(logits[at : at + n])
                at += n
            batch.commit(lens)
        return out

    result: dict = {"model": a.model, "cells": {}}
    ok = True
    for r in [int(x) for x in a.rows.split(",")]:
        for name, lens in (("plain", [1] * r), ("window", [1, 2] + [1] * (r - 2))):
            before = dict(row_lockstep.STATS)
            together = run(list(range(r)), lens)
            shared = row_lockstep.STATS["shared_calls"] - before["shared_calls"]
            same = True
            for i in range(r):
                solo = run([i], [lens[i]])[0]
                same = same and all(
                    bool(mx.array_equal(x, y))
                    for x, y in zip(together[i], solo, strict=True)
                )
            cell = f"{name}-{r}"
            result["cells"][cell] = {
                "solo_equals_concurrent": same,
                "lockstep_shared_calls": shared,
            }
            print(
                f"{cell}: solo == concurrent: {same} (lockstep shared calls {shared})",
                flush=True,
            )
            # rows share projections only when at least two of them are plain one-token rows (window rows run their own call)
            expect_shared = sum(1 for n in lens if n == 1) >= 2
            result["cells"][cell]["lockstep_expected"] = expect_shared
            ok = ok and same and (shared > 0 if expect_shared else shared == 0)
            mx.clear_cache()
    result["ok"] = ok
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
    print(f"verdict: {'PASS' if ok else 'FAIL'}")
    print("complete: true")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
