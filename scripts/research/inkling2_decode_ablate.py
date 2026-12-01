"""What does each part of an Inkling decode step cost when the rest runs unsynced? Ablation by stubbing (timing only, outputs are meaningless).

    inkling2_decode_ablate.py --model DIR [--steps 40]                (gpuq only)

The per-module profile evaluates every module on its own, which adds a sync per call and distorts the shares. Here the step runs as
served (one eval per token) and one part at a time is replaced by a trivial stub of the same output shape: the step time that
disappears is what the part costs inside the pipelined step. Variants: plain; no attention; no MoE; no message controllers; no
attention-residual mixing; no attention and no MoE (what is left: the controllers, residual mixing, convolutions, head)."""

from __future__ import annotations

import argparse
import os
import statistics
import sys
import time


def main() -> int:
    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.models.inkling2 import language as L

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=40)
    a = ap.parse_args()
    model, processor = load(os.path.expandvars(a.model))
    tok = getattr(processor, "tokenizer", processor)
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

    def step_time() -> float:
        cache = model.make_cache()
        out = lm(mx.array(ids)[None], cache=cache)
        token = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
        mx.eval(token)
        times = []
        for i in range(a.steps + 8):
            t0 = time.perf_counter()
            out = lm(token[:, None], cache=cache)
            token = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
            mx.eval(token)
            if i >= 8:
                times.append(time.perf_counter() - t0)
        return statistics.median(times)

    stubs = {
        "attention": (L.Attention, lambda self, x, *args, **kw: mx.zeros_like(x)),
        "moe": (L.SparseMoE, lambda self, x, **kw: x),
        "controllers": (L.MessageController, lambda self, x, message: x),
        "cheap controllers": (
            L.MessageController,
            lambda self, x, message: x + 0.0 * message,
        ),
        "residual": (
            L.AttentionResidual,
            lambda self, blocks, partial: mx.broadcast_to(
                partial[..., None, :],
                (
                    *partial.shape[:-1],
                    1 if self.query.ndim == 1 else self.query.shape[0],
                    partial.shape[-1],
                ),
            ),
        ),
    }
    variants = {
        "plain": (),
        "no attention": ("attention",),
        "no moe": ("moe",),
        "no controllers": ("controllers",),
        "controllers as one add (message still consumed)": ("cheap controllers",),
        "no residual mixing": ("residual",),
        "no attention, no moe": ("attention", "moe"),
    }
    base = None
    for name, drop in variants.items():
        saved = []
        for key in drop:
            cls, fn = stubs[key]
            saved.append((cls, cls.__call__))
            cls.__call__ = fn
        try:
            t = step_time()
        finally:
            for cls, orig in saved:
                cls.__call__ = orig
        base = base or t
        print(
            f"ABLATE {name}: {t * 1e3:.2f} ms/step ({1 / t:.1f} tok/s), {100 * (base - t) / base:+.0f}% vs plain",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
