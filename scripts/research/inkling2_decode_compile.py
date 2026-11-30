"""Does fusing the small ops of an Inkling decode step recover the gap to the bandwidth roofline? mx.compile on the pure sub-modules.

    inkling2_decode_compile.py --model DIR [--steps 48]                (gpuq only)

The stock decode step is 31 ms of which 5 ms is host graph building; the weights need 9 ms of bandwidth. Kernel count is the suspect: each
layer application runs attention-residual mixing, message controllers, attention, short convolutions, a router and the experts as
hundreds of small ops. Variants (each a fresh prefill of the same 512-token prompt, then greedy T=1 steps):
  plain      stock classes
  moe        SparseMoE.__call__ under mx.compile
  residual   AttentionResidual + MessageController under mx.compile
  all        both
Prints median step time per variant and whether the greedy tokens equal the plain run's. Compiled elementwise graphs keep per-op dtypes, so
equality is expected; any difference is reported, not hidden."""

from __future__ import annotations

import argparse
import functools
import os
import statistics
import sys
import time


def patch(cls, label, patched):
    orig = cls.__call__
    store = "_compiled_" + label

    def call(self, *args, **kwargs):
        if kwargs:  # keyword arguments (speculative_verify) stay eager
            return orig(self, *args, **kwargs)
        fn = self.__dict__.get(store)
        if fn is None:
            import mlx.core as mx

            fn = mx.compile(functools.partial(orig, self))
            self.__dict__[store] = fn
        return fn(*args)

    cls.__call__ = call
    patched.append((cls, orig))


def unpatch(patched):
    for cls, orig in patched:
        cls.__call__ = orig
    patched.clear()


def run(model, tok, steps):
    import mlx.core as mx

    lm = model.language_model
    prompt = tok.apply_chat_template(
        [
            {
                "role": "user",
                "content": "The quick brown fox jumps over the lazy dog. " * 40
                + "What is 2+3?",
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    ids = tok.encode(prompt, add_special_tokens=False)[:512]
    cache = model.make_cache()
    out = lm(mx.array(ids)[None], cache=cache)
    logits = getattr(out, "logits", out)
    mx.eval(logits)
    token = mx.argmax(logits[:, -1], axis=-1)
    times, toks = [], []
    for i in range(steps + 8):
        t0 = time.perf_counter()
        out = lm(token[:, None], cache=cache)
        token = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
        mx.eval(token)
        if i >= 8:
            times.append(time.perf_counter() - t0)
            toks.append(int(token.item()))
    return statistics.median(times), toks


def main() -> int:
    from mlx_vlm import load
    from mlx_vlm.models.inkling2 import language as L

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=48)
    a = ap.parse_args()
    model, processor = load(os.path.expandvars(a.model))
    tok = getattr(processor, "tokenizer", processor)
    variants = {
        "plain": [],
        "moe": [(L.SparseMoE, "moe")],
        "residual": [(L.AttentionResidual, "res"), (L.MessageController, "ctl")],
        "all": [
            (L.SparseMoE, "moe"),
            (L.AttentionResidual, "res"),
            (L.MessageController, "ctl"),
        ],
    }
    base = None
    bad = 0
    for name, targets in variants.items():
        patched: list = []
        for cls, label in targets:
            patch(cls, label, patched)
        try:
            med, toks = run(model, tok, a.steps)
        finally:
            unpatch(patched)
        base = base or toks
        same = toks == base
        bad += not same
        print(
            f"VARIANT {name}: {med * 1e3:.2f} ms/step ({1 / med:.1f} tok/s) tokens {'equal' if same else 'DIFFER'}",
            flush=True,
        )
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
