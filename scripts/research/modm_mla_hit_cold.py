"""MODM M-6g: does a prefix-cache hit run the MLA layers in the same form as the cold prefill?

Loads a model through the engine's own loader (set YUNSHU_SPLIT_ROUTED=1 for a routed-expert checkpoint to get the 64-aligned
split prefill), runs ``cut + s`` prompt tokens twice: cold (one prefill piece) and hit (an aligned checkpoint at ``cut``, a multiple of 64,
restored as an APC hit does: the prefill-only expanded K/V slots empty, the model re-expands from the compact latent;
then the suffix of ``s`` tokens). The last-row logits must be bit-equal for every
suffix length. Exit 0 = every suffix equal, 1 = a difference, 2 = load failed.

usage: modm_mla_hit_cold.py --model DIR [--cut 256] [--suffixes 1,8,9,64,100]
"""

from __future__ import annotations

import argparse
import os
import sys


def parse_suffixes(text: str) -> list[int]:
    out = [int(p) for p in text.split(",") if p.strip()]
    if not out or any(s < 1 for s in out):
        raise ValueError(f"suffix lengths must be >= 1: {text!r}")
    return out


def verdict(rows: list[tuple[int, bool, float]]) -> tuple[int, str]:
    """rows: (suffix, bit_equal, max_abs_diff)."""
    bad = [r for r in rows if not r[1]]
    if bad:
        return 1, "FAIL hit != cold for suffix " + ",".join(str(r[0]) for r in bad)
    return 0, "PASS hit == cold for every suffix"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cut", type=int, default=256)
    ap.add_argument("--suffixes", default="1,8,9,64,100")
    ap.add_argument(
        "--cold-reexpand",
        action="store_true",
        help="drop the cold run's prefill-only slots before its tail (it re-expands the whole latent like a hit)",
    )
    ap.add_argument(
        "--layerdiff",
        action="store_true",
        help="for the first failing suffix with a body, print the first decoder module whose body rows differ",
    )
    a = ap.parse_args()
    suffixes = parse_suffixes(a.suffixes)
    if a.cut % 64:
        raise SystemExit("--cut must be a multiple of 64 (an aligned checkpoint)")
    try:
        import mlx.core as mx
        from mlx_vlm.models.cache import KVCache, make_prompt_cache

        from yunshu_engine.engine import Engine
        from yunshu_engine.kernels import gdn_prefill

        engine = Engine(a.model)
        engine.load()
        lm = engine._model.language_model
    except Exception as exc:
        print(f"LOAD FAILED {type(exc).__name__}: {exc}", flush=True)
        return 2
    split = bool(getattr(lm, "_yunshu_split_generic", None))
    print(f"split generic engaged: {split}", flush=True)

    def scope():
        import contextlib

        return gdn_prefill.prefill_scope(True) if split else contextlib.nullcontext()

    def logits(ids, cache):
        with scope():
            out = lm(ids, cache=cache)
        res = out.logits if hasattr(out, "logits") else out
        last = res[:, -1].astype(mx.float32)
        mx.eval(last)
        return last

    def drop_prefill_only(cache):
        for layer in cache:
            subs = getattr(layer, "caches", None)
            if subs and isinstance(subs[-1], KVCache) and len(subs) > 1:
                layer.caches = (*subs[:-1], KVCache())

    def recorded(fn):
        """Run ``fn()`` with every decoder layer, its attention, its indexer and its MLP recording their first output; returns
        [(name, array)] in execution order."""
        from mlx_vlm.models.cache import make_prompt_cache as _  # noqa: F401

        seen: list = []
        swapped = []
        body = getattr(lm, "model", lm)
        for i, layer in enumerate(getattr(body, "layers", [])):
            targets = [(f"layer{i}", layer)]
            attn = getattr(layer, "self_attn", None) or getattr(
                layer, "linear_attn", None
            )
            if attn is not None:
                targets.append((f"layer{i}.attn", attn))
                if getattr(attn, "indexer", None) is not None:
                    targets.append((f"layer{i}.indexer", attn.indexer))
            if getattr(layer, "mlp", None) is not None:
                targets.append((f"layer{i}.mlp", layer.mlp))
            for name, mod in targets:
                base = type(mod)

                def make(base, name):
                    def __call__(self, *args, **kw):
                        out = base.__call__(self, *args, **kw)
                        first = out[0] if isinstance(out, tuple) else out
                        if isinstance(first, mx.array):
                            seen.append((name, first))
                        return out

                    return __call__

                mod.__class__ = type(
                    "Rec" + base.__name__, (base,), {"__call__": make(base, name)}
                )
                swapped.append((mod, base))
        try:
            fn()
            mx.eval([a for _, a in seen])
        finally:
            for mod, base in swapped:
                mod.__class__ = base
        return seen

    def first_divergence(cold_seen, hit_seen):
        for (name, c), (_, h) in zip(cold_seen, hit_seen, strict=False):
            n = min(
                int(c.shape[1]) if c.ndim > 2 else 0,
                int(h.shape[1]) if h.ndim > 2 else 0,
            )
            if n == 0:
                continue
            cc, hh = c[:, -n:], h[:, -n:]
            if not bool(mx.array_equal(cc, hh)):
                return name, float(
                    mx.max(mx.abs(cc.astype(mx.float32) - hh.astype(mx.float32)))
                )
        return None

    rows = []
    vocab = 50
    for s in suffixes:
        # the driver cuts a split-invariant prompt on 64-row boundaries: a body of whole 64-row pieces, then a tail < 64 rows
        body, tail = (s // 64) * 64, s % 64
        total = a.cut + s
        ids = (mx.arange(1, total + 1, dtype=mx.int32) * 7 % vocab + 3)[None]
        end = a.cut + body
        cold_cache = make_prompt_cache(lm)
        hit_cache = make_prompt_cache(lm)
        # cold: the aligned region in one piece (expanded K/V cached as it goes); hit: a checkpoint at ``cut`` restored
        # (prefill-only slots empty), then the rest of the aligned region; both end with the same tail piece
        cold = logits(ids[:, :end], cold_cache)
        if a.cold_reexpand:
            drop_prefill_only(cold_cache)
        if tail:
            cold = logits(ids[:, end:], cold_cache)
        hit = logits(ids[:, : a.cut], hit_cache)
        drop_prefill_only(hit_cache)
        if body:
            hit = logits(ids[:, a.cut : end], hit_cache)
        if tail:
            hit = logits(ids[:, end:], hit_cache)
        if a.layerdiff and body and not bool(mx.array_equal(cold, hit)):
            cold_c, hit_c = make_prompt_cache(lm), make_prompt_cache(lm)
            cold_seen = recorded(lambda: logits(ids[:, :end], cold_c))
            logits(ids[:, : a.cut], hit_c)
            drop_prefill_only(hit_c)
            hit_seen = recorded(lambda: logits(ids[:, a.cut : end], hit_c))
            print(
                f"  layerdiff suffix {s} body rows: first divergence {first_divergence(cold_seen, hit_seen)}",
                flush=True,
            )
        equal = bool(mx.array_equal(cold, hit))
        diff = float(mx.max(mx.abs(cold - hit)))
        rows.append((s, equal, diff))
        print(
            f"suffix {s:4d} (body {body}, tail {tail}): equal={equal} max_abs_diff={diff:.3e}",
            flush=True,
        )
    rc, text = verdict(rows)
    print(text, flush=True)
    return rc


if __name__ == "__main__":
    rc = main()
    sys.stdout.flush()
    os._exit(rc)
