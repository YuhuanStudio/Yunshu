"""Generic-layer speculative windows: bit identity with plain decode, solo and beside other rows (SPEC-GENERIC slice 1).

Two parts on one model directory (a T1 tiny checkpoint such as ``tiny/glm5_mtp``; run on the M3 via m3run, or through gpuq).

``layer``: teacher forced, no drafter. Rows decode a fixed token sequence through ``GenericBatch`` windows of mixed length
whose kept length is partial on some rounds (accept / reject / rollback by ``commit``). Every kept position's logits and every
row's cache after the last commit must equal the plain one-token decode of the same sequence bit for bit, and a row beside
other rows must equal the same row alone.

``engine``: the served path. ``YUNSHU_GENERIC_HEAD=request`` loads the checkpoint's MTP head; the same greedy requests run
with ``spec_decode`` off, with the real head, and with an oracle drafter (the plain run's own continuation, one wrong token
every few windows: long accepts and rejections), each solo and several at once. Text, token ids and logprobs must be equal;
the arm fails closed when it drafted nothing. Accepted length (tokens per window) is reported per arm.

usage: generic_spec_window_probe.py --model DIR [--part layer|engine|both] [--rows 2,4] [--out F]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from types import SimpleNamespace


def schedule(i: int, rounds: int) -> list[tuple[int, int]]:
    """Row ``i``'s windows: (window length n, kept length used). Mixed lengths 1..8 (a copied run is a window of up to 8: pending + 7), rejections on some rounds."""
    out = []
    for s in range(rounds):
        n = 1 + (s * 3 + i) % 8
        used = n if (s + i) % 3 else max(1, n - 1 - (s % 2))
        out.append((n, min(used, n)))
    return out


def layer_part(model: str, rows_list: list[int], ctx: int, rounds: int) -> dict:
    import mlx.core as mx

    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver import generic

    engine = Engine(model)
    engine.load()
    lm = engine._model.language_model
    vocab = generic._probe_vocab(lm)

    def make_row(i: int):
        cache = generic.new_cache(lm)
        n = ctx + 17 * i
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

    def seq(i: int, length: int) -> list[int]:
        return [(5 * j + 13 * i + 1) % vocab + 1 for j in range(length)]

    def run_spec(ids: list[int]):
        """Windows per the rows' schedules together; per row the kept logits and the final cache arrays."""
        batch = generic.GenericBatch(lm)
        rows = [make_row(i) for i in ids]
        batch.join(rows)
        at = {i: 0 for i in ids}
        kept: dict[int, list] = {i: [] for i in ids}
        plan = {i: schedule(i, rounds) for i in ids}
        for s in range(rounds):
            lens = [plan[i][s][0] for i in ids]
            toks = mx.array(
                [
                    t
                    for i, n in zip(ids, lens, strict=True)
                    for t in seq(i, at[i] + n)[at[i] :]
                ]
            )
            logits = batch.forward(lens, toks)
            mx.eval(logits, *batch.arrays())
            start = 0
            for i, n in zip(ids, lens, strict=True):
                used = plan[i][s][1]
                kept[i].append(logits[start : start + used])
                start += n
                at[i] += used
            batch.commit([plan[i][s][1] for i in ids])
        mx.eval(*batch.arrays())
        arrays = {
            i: [mx.array(a) for a in generic.cache_arrays(r.cache)]
            for i, r in zip(ids, rows, strict=True)
        }
        return (
            {i: mx.concatenate(kept[i]) for i in ids},
            arrays,
            at,
            dict(zip(ids, rows, strict=True)),
        )

    def run_plain(i: int, length: int):
        batch = generic.GenericBatch(lm)
        row = make_row(i)
        batch.join([row])
        toks = seq(i, length)
        out = []
        for t in toks:
            logits = batch.forward([1], mx.array([t]))
            mx.eval(logits, *batch.arrays())
            out.append(logits)
            batch.commit([1])
        mx.eval(*batch.arrays())
        return (
            mx.concatenate(out),
            [mx.array(a) for a in generic.cache_arrays(row.cache)],
            row,
        )

    def go_on(i: int, row, start: int, steps: int):
        """Plain decode of ``steps`` more tokens on ``row``'s cache: the cache's future behaviour, buffer tails aside."""
        batch = generic.GenericBatch(lm)
        batch.join([row])
        out = []
        for t in seq(i, start + steps)[start:]:
            logits = batch.forward([1], mx.array([t]))
            mx.eval(logits, *batch.arrays())
            out.append(logits)
            batch.commit([1])
        return mx.concatenate(out)

    cells: dict = {}
    for r in rows_list:
        together, arrays_t, at, rows_t = run_spec(list(range(r)))
        for i in range(r):
            solo, arrays_s, at_s, _ = run_spec([i])
            plain, arrays_p, row_p = run_plain(i, at[i])
            same_solo = bool(mx.array_equal(together[i], solo[i])) and all(
                bool(mx.array_equal(a, b))
                for a, b in zip(arrays_t[i], arrays_s[i], strict=True)
            )
            arrays_equal = all(
                a.shape == b.shape and bool(mx.array_equal(a, b))
                for a, b in zip(arrays_t[i], arrays_p, strict=True)
            )
            logits_equal = bool(mx.array_equal(together[i], plain))
            # the cache after the last commit behaves as the plain cache: 40 more plain steps (past 256 positions) equal bit for bit
            future_equal = bool(
                mx.array_equal(
                    go_on(i, rows_t[i], at[i], 40), go_on(i, row_p, at[i], 40)
                )
            )
            same_plain = logits_equal and future_equal
            if not same_plain:
                wrong = [
                    j
                    for j in range(plain.shape[0])
                    if not bool(mx.array_equal(together[i][j], plain[j]))
                ]
                bad = [
                    (
                        k,
                        tuple(a.shape),
                        float(
                            mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))
                        ),
                    )
                    for k, (a, b) in enumerate(zip(arrays_t[i], arrays_p, strict=True))
                    if a.shape != b.shape or not bool(mx.array_equal(a, b))
                ]
                print(
                    f"  differs: logit positions {wrong[:10]} of {plain.shape[0]}; cache arrays (index, shape, max abs diff) {bad[:12]}",
                    flush=True,
                )
            cells[f"rows{r}-row{i}"] = {
                "kept_positions": at[i],
                "windows_equal_plain_decode": same_plain,
                "cache_buffers_bitwise_equal": arrays_equal,
                "concurrent_equals_solo": same_solo,
            }
            print(
                f"rows={r} row={i}: kept {at[i]} positions, window == plain: {same_plain} (logits {logits_equal}, next 40 steps {future_equal}, cache buffers bitwise {arrays_equal}), concurrent == solo: {same_solo}",
                flush=True,
            )
        mx.clear_cache()
    ok = bool(cells) and all(
        c["windows_equal_plain_decode"]
        and c["concurrent_equals_solo"]
        and c["kept_positions"] > 0
        for c in cells.values()
    )
    return {"ok": ok, "cells": cells}


async def engine_part(model: str, tokens: int, conc: int) -> dict:
    os.environ["YUNSHU_GENERIC_HEAD"] = "request"
    from yunshu_engine.engine import Engine
    from yunshu_engine.round_driver import mtp_head

    windows = {"n": 0}
    observe = mtp_head.MtpDrafter.observe

    def counting(self, drafted, landed):
        if drafted:
            windows["n"] += 1
        return observe(self, drafted, landed)

    mtp_head.MtpDrafter.observe = counting
    eng = Engine(model)
    await eng.start()
    try:
        prompts = [
            "Count from one to twenty in words.",
            "Name the planets, one per line.",
            "Write the alphabet, then write it again backwards.",
        ]

        async def one(p: str, spec: bool) -> dict:
            out = await eng.generate(
                messages=[{"role": "user", "content": p}],
                max_tokens=tokens,
                temperature=0.0,
                logprobs=True,
                top_logprobs=2,
                spec_decode=spec,
                enable_thinking=False,
            )
            return {
                "text": out["text"],
                "ids": [e["token_id"] for e in out["logprobs"]],
                "lp": [
                    (e["logprob"], [t["logprob"] for t in e["top_logprobs"]])
                    for e in out["logprobs"]
                ],
                "prompt_tokens": out["prompt_tokens"],
            }

        async def arm(spec: bool, together: bool) -> tuple[list[dict], int, int]:
            driver = eng._batch_runner.driver  # built with the first request
            d0, a0 = (driver.drafted, driver.accepted) if driver is not None else (0, 0)
            windows["n"] = 0
            if together:
                res = await asyncio.gather(
                    *[one(prompts[k % len(prompts)], spec) for k in range(conc)]
                )
            else:
                res = [await one(p, spec) for p in prompts]
            driver = eng._batch_runner.driver
            return res, driver.drafted - d0, driver.accepted - a0

        ref, d, _ = await arm(False, False)
        result: dict = {"arms": {}, "ok": True}
        if d:
            result["ok"] = False
            result["spec_off_drafted"] = d

        def same(res: list[dict], base: list[dict]) -> bool:
            return all(x == base[k % len(base)] for k, x in enumerate(res)) and all(
                len(x["ids"]) > 8 for x in res
            )

        def record(name: str, res, drafted: int, accepted: int, base) -> None:
            ok = same(res, base) and drafted > 0
            result["arms"][name] = {
                "drafted": drafted,
                "accepted": accepted,
                "accept_rate": round(accepted / drafted, 3) if drafted else None,
                "windows": windows["n"],
                "accepted_length": round(1 + accepted / windows["n"], 3)
                if windows["n"]
                else None,
                "identical_to_spec_off": same(res, base),
                "ok": ok,
            }
            result["ok"] = result["ok"] and ok
            print(
                f"{name}: {windows['n']} windows, drafted {drafted}, accepted {accepted} (accepted length {result['arms'][name]['accepted_length']} tokens per window), identical to spec off: {same(res, base)}",
                flush=True,
            )

        res, d, a = await arm(True, False)
        record("head_solo", res, d, a, ref)
        res, d, a = await arm(True, True)
        record("head_concurrent", res, d, a, ref)

        # the oracle: the plain run's own continuation (full accepts), one wrong token in every fourth window (rejection + rollback)
        by_ctx = {
            k: (ref[k]["prompt_tokens"], ref[k]["ids"]) for k in range(len(prompts))
        }
        calls = {"n": 0}

        def oracle(self, context, room):
            for plen, ids in by_ctx.values():
                gen = len(context) - plen
                if gen > 0 and context[plen : plen + gen] == ids[:gen]:
                    out = list(ids[gen : gen + room])
                    calls["n"] += 1
                    if out and calls["n"] % 4 == 0:
                        out[-1] = (out[-1] + 1) % 1000 + 1
                    return out
            return []

        real = mtp_head.MtpDrafter._propose
        mtp_head.MtpDrafter._propose = oracle
        try:
            res, d, a = await arm(True, False)
            record("oracle_solo", res, d, a, ref)
            res, d, a = await arm(True, True)
            record("oracle_concurrent", res, d, a, ref)
        finally:
            mtp_head.MtpDrafter._propose = real
        return result
    finally:
        mtp_head.MtpDrafter.observe = observe
        await eng.stop()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--part", default="both", choices=["layer", "engine", "both"])
    ap.add_argument("--rows", default="2,4")
    ap.add_argument("--ctx", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--tokens", type=int, default=96)
    ap.add_argument("--conc", type=int, default=6)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    result: dict = {"model": a.model}
    if a.part in ("layer", "both"):
        result["layer"] = layer_part(
            a.model, [int(x) for x in a.rows.split(",")], a.ctx, a.rounds
        )
    if a.part in ("engine", "both"):
        result["engine"] = asyncio.run(engine_part(a.model, a.tokens, a.conc))
    ok = all(result[k]["ok"] for k in ("layer", "engine") if k in result)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(result, f, indent=1)
    print(f"verdict: {'PASS' if ok else 'FAIL'}")
    print("complete: true")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
