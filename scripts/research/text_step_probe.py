"""Decode step time of a text checkpoint, three ways, to find where the round driver's generic layer loses time.

  stock      mlx-lm ``generate_step`` on mlx-lm's own caches (the text fast path's loop)
  stockvlm   the same loop on the caches the driver builds (``TextLM.make_cache``: mlx-vlm KVCache)
  driver     one row on ``RoundDriver`` on the generic layer over ``TextModelAdapter``

Each variant prefills ``ids`` (all but the last token in chunks, as the stock loop does), then decodes
``n`` greedy tokens; the reported time starts after the first generated token, so prefill is excluded.

  text_step_probe.py --model DIR --ctx 1024 --n 128 --reps 3 --out F.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

VARIANTS = ("stock", "stockvlm", "driver", "stockban", "driverban", "dense", "denseban")


def prompt_ids(ctx: int, vocab: int) -> list[int]:
    """Deterministic prompt of ``ctx`` token ids inside the vocabulary (content does not matter for step time)."""
    return [4 + (7 * i + 13 * (i // 5)) % (vocab - 4) for i in range(ctx)]


def ban_ids(model) -> list[int]:
    """A static ban like a checkpoint's default suppress list (the padding ids above the tokenizer)."""
    vocab = int(model.args.vocab_size)
    return list(range(vocab - 16, vocab))


def run_stock(model, ids, n, vlm_cache=False, ban=False):
    import mlx.core as mx
    from mlx_lm.generate import generate_step

    kwargs = {"stream": mx.cpu} if mx.default_device() == mx.cpu else {}
    if ban:
        from yunshu_engine.text_logit_processors import TokenBan

        kwargs["logits_processors"] = [TokenBan(ban_ids(model))]
    if vlm_cache:
        from yunshu_engine.round_driver.textlm import TextLM

        kwargs["prompt_cache"] = TextLM(model).make_cache()
    toks, stamp = [], None
    for tok, _ in generate_step(
        mx.array(ids, dtype=mx.int32), model, max_tokens=n, **kwargs
    ):
        toks.append(int(tok))
        if len(toks) == 1:
            stamp = time.perf_counter()
    return toks, time.perf_counter() - stamp


def run_driver(model, ids, n, chunk=2048, ban=False, dense=False):
    import mlx.core as mx

    from yunshu_engine.arch import registry
    from yunshu_engine.round_driver import driver as drv
    from yunshu_engine.round_driver.composed import ComposedLayer
    from yunshu_engine.round_driver.layer import language_model
    from yunshu_engine.round_driver.textlm import TextModelAdapter

    adapter = TextModelAdapter(model)
    feats = adapter.get_input_embeddings(
        mx.array(ids, dtype=mx.int32)[None], None, mask=None
    )
    req = drv.Request(
        ids,
        n,
        handle="probe",
        prompt_kwargs=feats.to_dict(),
        draft=False,
    )
    if ban:
        from yunshu_engine.batch_runner import TokenMaskProcessor

        req.processors = [TokenMaskProcessor(suppress=ban_ids(model))]
    d = drv.RoundDriver(
        adapter,
        layer=ComposedLayer(
            registry.adapter("dense" if dense else "generic"), language_model(adapter)
        ),
        stop_tokens=set(),
        chunk=chunk,
        apc=None,
    )
    if dense and type(d.batch).__name__ != "DenseBatch":
        raise RuntimeError("the dense layer was not selected for this model")
    d.add(req)
    toks, stamp = [], None
    while d.busy():
        for e in d.step():
            toks.append(int(e.token))
            if len(toks) == 1:
                stamp = time.perf_counter()
    return toks, time.perf_counter() - stamp


def measure(variant, model, ids, n):
    if variant == "stock":
        return run_stock(model, ids, n)
    if variant == "stockvlm":
        return run_stock(model, ids, n, vlm_cache=True)
    if variant == "stockban":
        return run_stock(model, ids, n, ban=True)
    if variant in ("dense", "denseban"):
        return run_driver(model, ids, n, ban=variant == "denseban", dense=True)
    return run_driver(model, ids, n, ban=variant == "driverban")


def step_split(model, ids, n, dense):
    """Per decode step, synchronous: ms to BUILD the graph (host) and ms to run it (GPU wait), for the dense batch's
    forward or the model's own call, on one row. Tells host-bound from GPU-bound."""
    from types import SimpleNamespace

    import mlx.core as mx

    from yunshu_engine.round_driver import dense as dense_mod
    from yunshu_engine.round_driver.textlm import TextLM

    lm = TextLM(model)
    cache = lm.make_cache()
    lm(mx.array(ids, dtype=mx.int32)[None], cache=cache)
    mx.eval([c.keys for c in cache])
    batch = None
    if dense:
        batch = dense_mod.DenseBatch(lm)
        batch.join([SimpleNamespace(cache=cache, n=len(ids), slot=None, generated=0)])
    build, run = [], []
    tok = ids[-1]
    for _ in range(n):
        t0 = time.perf_counter()
        if dense:
            out = batch.forward([1], mx.array([tok], dtype=mx.int32))
        else:
            out = lm(mx.array([[tok]], dtype=mx.int32), cache=cache)[0]
        t1 = time.perf_counter()
        mx.eval(out)
        t2 = time.perf_counter()
        if dense:
            batch.commit([1])
        tok = int(mx.argmax(out[-1]).item())
        build.append(1000 * (t1 - t0))
        run.append(1000 * (t2 - t1))
    half = n // 4  # drop the warm-up quarter
    return sum(build[half:]) / (n - half), sum(run[half:]) / (n - half)


def summarize(rows):
    """Median decode tok/s per (ctx, variant) from probe rows."""
    out: dict = {}
    for r in rows:
        out.setdefault((r["ctx"], r["variant"]), []).append(r["tps"])
    return {k: sorted(v)[len(v) // 2] for k, v in sorted(out.items())}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--ctx", type=int, nargs="+", default=[1024, 8192])
    p.add_argument("--n", type=int, default=128)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    from mlx_lm.utils import load_model

    model, config = load_model(Path(a.model), lazy=False)
    vocab = int(config.get("vocab_size", 32000))
    rows = []
    with open(a.out, "x") as fh:
        for ctx in a.ctx:
            ids = prompt_ids(ctx, vocab)
            for rep in range(a.reps):
                references: dict = {}
                for variant in VARIANTS:
                    toks, secs = measure(variant, model, ids, a.n)
                    if len(toks) != a.n:
                        sys.exit(f"{variant}: {len(toks)} tokens, wanted {a.n}")
                    group = variant.endswith("ban")
                    reference = references.setdefault(group, toks)
                    row = dict(
                        ctx=ctx,
                        rep=rep,
                        variant=variant,
                        tps=round((a.n - 1) / secs, 2),
                        ms_per_token=round(1000 * secs / (a.n - 1), 3),
                        same_tokens=toks == reference,
                    )
                    rows.append(row)
                    fh.write(json.dumps(row) + "\n")
                    fh.flush()
                    print(json.dumps(row), flush=True)
        for ctx in a.ctx:
            ids = prompt_ids(ctx, vocab)
            for dense in (False, True):
                try:
                    b, r = step_split(model, ids, 48, dense)
                except Exception as exc:  # the dense batch may not apply to this model
                    print("split", ctx, dense, "failed", exc, flush=True)
                    continue
                row = dict(
                    ctx=ctx,
                    split="dense" if dense else "stock",
                    build_ms=round(b, 3),
                    run_ms=round(r, 3),
                )
                fh.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
        for k, v in summarize(rows).items():
            print("median", k, v, flush=True)
        fh.write(json.dumps(dict(complete=True)) + "\n")


if __name__ == "__main__":
    main()
