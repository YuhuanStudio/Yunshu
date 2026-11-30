"""Per-module time of an Inkling-2-Mini decode step (stock classes): each sub-module is evaluated and timed on its own.

    inkling2_decode_profile.py --model DIR [--steps 16]                (gpuq only)

Every call of the listed modules is wrapped: run it, mx.eval its output, add the wall time to its bucket. The forced sync adds a fixed cost per
call (reported as `sync floor`: an eval of a tiny array), so a bucket's time minus calls x floor is what the module itself takes. Buckets are
summed over one step (48 layer applications) and averaged over the steps. Not a replacement for a GPU trace, but it ranks the buckets."""

from __future__ import annotations

import argparse
import collections
import os
import sys
import time


def main() -> int:
    import mlx.core as mx
    from mlx_vlm import load
    from mlx_vlm.models.inkling2 import language as L

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--steps", type=int, default=16)
    a = ap.parse_args()
    model, processor = load(os.path.expandvars(a.model))
    tok = getattr(processor, "tokenizer", processor)
    lm = model.language_model

    t = collections.defaultdict(float)
    n = collections.Counter()

    def wrap(cls, name):
        orig = cls.__call__

        def call(self, *args, **kwargs):
            t0 = time.perf_counter()
            out = orig(self, *args, **kwargs)
            mx.eval(out)
            t[name] += time.perf_counter() - t0
            n[name] += 1
            return out

        cls.__call__ = call
        return cls, orig

    undo = [
        wrap(L.AttentionResidual, "attention_residual"),
        wrap(L.MessageController, "message_controller"),
        wrap(L.Attention, "attention"),
        wrap(L.ShortConvolution, "short_conv"),
        wrap(L.SparseMoE, "moe"),
    ]
    # the experts inside the MoE: time the routed matmuls apart from the router when the module exposes them
    for cls in (L.SwitchGLU,):
        undo.append(wrap(cls, "experts_switch_glu"))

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
    token = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
    mx.eval(token)
    for _ in range(6):  # warm
        out = lm(token[:, None], cache=cache)
        token = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
        mx.eval(token)
    t.clear()
    n.clear()
    total = 0.0
    for _ in range(a.steps):
        t0 = time.perf_counter()
        out = lm(token[:, None], cache=cache)
        token = mx.argmax(getattr(out, "logits", out)[:, -1], axis=-1)
        mx.eval(token)
        total += time.perf_counter() - t0
    x = mx.zeros((1,))
    mx.eval(x)
    t0 = time.perf_counter()
    for _ in range(200):
        mx.eval(x + 1)
    floor = (time.perf_counter() - t0) / 200
    print(
        f"STEP total {total / a.steps * 1e3:.2f} ms with the forced syncs; sync floor {floor * 1e6:.0f} us per eval",
        flush=True,
    )
    for name in sorted(t, key=t.get, reverse=True):
        per_step = t[name] / a.steps * 1e3
        calls = n[name] / a.steps
        print(
            f"BUCKET {name}: {per_step:.2f} ms/step in {calls:.0f} calls ({per_step / max(calls, 1) * 1e3:.0f} us each; minus floor {(per_step - calls * floor * 1e3):.2f} ms)",
            flush=True,
        )
    for cls, orig in undo:
        cls.__call__ = orig
    return 0


if __name__ == "__main__":
    sys.exit(main())
