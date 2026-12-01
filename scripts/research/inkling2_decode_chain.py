"""Latency of one extra dependent elementwise kernel inside the pipelined Inkling decode step.

    inkling2_decode_chain.py --model DIR [--steps 40]                (gpuq only)

The attention module's output gets N extra dependent tiny elementwise ops per application (48 per step): the step time against N gives the cost of a
serial dependent dispatch (per op and per step), the number that decides whether shortening the dependent chain of small kernels or the bytes read
is the lever."""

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

    orig = L.Attention.__call__

    def make(n):
        def call(self, *args, **kw):
            y = orig(self, *args, **kw)
            for _ in range(n):
                y = y * 1.0001
            return y

        return call

    base = None
    for n in (0, 8, 16, 32, 0):
        L.Attention.__call__ = make(n)
        try:
            t = step_time()
        finally:
            L.Attention.__call__ = orig
        base = base if base is not None else t
        extra = (t - base) * 1e6 / max(n * 48, 1)
        print(
            f"CHAIN n={n}: {t * 1e3:.2f} ms/step, {extra:.1f} us per extra dependent op",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
