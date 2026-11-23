"""P-2.1-dsv4-compress: which step of a deepseek_v4 compressed-attention layer differs when the prompt is prefilled in two spans?

Taps (function level, inside mlx_vlm deepseek_v4.language): Compressor output (the pool after update_and_fetch), the
concatenated local+pooled kv handed to scaled_dot_product_attention, and its output. One piece vs [0,k)+[k,n) per cut; the
split prefill is forced on for deepseek_v4 in this process only. Prints one line per (layer, tap): equal / DIFFERS.

usage: dsv4_compress_probe.py --model DIR [--n 704] [--cuts 64,192,320,448] [--layers 2,3]
"""

from __future__ import annotations

import argparse
import sys


def joined(parts: list, axis: int | None):
    import mlx.core as mx

    if axis is None:  # a pool: the last span's returned pool is the whole history
        return parts[-1]
    return mx.concatenate(parts, axis=axis)


def compare_taps(cold: dict, cut: dict) -> dict[str, bool]:
    """cold/cut: tap name -> list over spans of arrays; the name's suffix says how to join (`pool` last, `seq2` axis 2)."""
    import mlx.core as mx

    out = {}
    for name, c in cold.items():
        parts = cut[name]
        axis = None if name.endswith(":pool") else 2
        j = joined(parts, axis)
        ref = c[0]
        out[name] = ref.shape == j.shape and bool(mx.array_equal(ref, j))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=704)
    ap.add_argument("--cuts", default="64,192,320,448")
    ap.add_argument("--layers", default="2,3")
    a = ap.parse_args()
    import mlx.core as mx
    from mlx_vlm.models.cache import make_prompt_cache
    from mlx_vlm.models.deepseek_v4 import language as dsv4

    from yunshu_engine import settings
    from yunshu_engine.arch.generic import hooks
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import gdn_prefill

    hooks.has_kv_compressor = lambda cfg: (
        False
    )  # probe only: force the split prefill on a compressor family
    settings.set_override("YUNSHU_SPLIT_WINDOWED", True)
    eng = Engine(a.model)
    eng.load()
    lm = eng._model.language_model
    print(
        "split generic installed:",
        getattr(lm, "_yunshu_split_generic", None),
        flush=True,
    )
    layers = {int(x) for x in a.layers.split(",")}
    cur = {"layer": None, "taps": {}}
    blocks = {}
    for name, m in lm.named_modules():
        if name.endswith(".attn") and isinstance(m, dsv4.CompressedAttention):
            blocks[id(m)] = int(name.split(".")[-2])

    indexer_comps = {
        id(m.indexer.compressor)
        for _, m in lm.named_modules()
        if isinstance(m, dsv4.SparseCompressedAttention)
    }
    comp_call = dsv4.Compressor.__call__

    def comp_tap(self, x, pool_cache, offset):
        out = comp_call(self, x, pool_cache, offset)
        if cur["layer"] in layers:
            tag = "indexer" if id(self) in indexer_comps else "attn"
            cur["taps"].setdefault(f"L{cur['layer']}:{tag}:pool", []).append(out)
        return out

    dsv4.Compressor.__call__ = comp_tap
    sdpa = dsv4.scaled_dot_product_attention

    def sdpa_tap(q, k, v, *args, **kw):
        out = sdpa(q, k, v, *args, **kw)
        if cur["layer"] in layers:
            cur["taps"].setdefault(f"L{cur['layer']}:sdpa_out:seq2", []).append(out)
        return out

    dsv4.scaled_dot_product_attention = sdpa_tap
    for cls in (dsv4.CompressedAttention, dsv4.SparseCompressedAttention):
        base = cls._attend

        def make(base):
            def _attend(self, x, q, kv, q_residual, mask, cache, offset):
                cur["layer"] = blocks.get(id(self))
                return base(self, x, q, kv, q_residual, mask, cache, offset)

            return _attend

        cls._attend = make(base)

    ids = mx.arange(1, a.n + 1, dtype=mx.int32)[None] % 997 + 3

    def run(spans):
        cur["taps"] = {}
        cache = make_prompt_cache(lm)
        at = 0
        for end in spans:
            with gdn_prefill.prefill_scope(True):
                out = lm(ids[:, at:end], cache=cache)
                mx.eval(out.logits if hasattr(out, "logits") else out)
            at = end
        taps = cur["taps"]
        mx.eval([x for v in taps.values() for x in v])
        return taps

    cold = run([a.n])
    if not cold:
        print("FAIL: no tap fired", flush=True)
        return 2
    again = compare_taps(cold, {k: v for k, v in run([a.n]).items()})
    print("control cold==cold:", all(again.values()), flush=True)
    for k in map(int, a.cuts.split(",")):
        res = compare_taps(cold, run([k, a.n]))
        print(
            f"cut {k}: "
            + "  ".join(
                f"{n}={'equal' if e else 'DIFFERS'}" for n, e in sorted(res.items())
            ),
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
