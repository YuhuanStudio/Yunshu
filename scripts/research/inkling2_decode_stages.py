"""Stage-level cost of an Inkling-2-Mini decode step inside the pipelined step: each stage is replaced by a stand-in of the same output shape that still
consumes its inputs (so nothing upstream is pruned by lazy evaluation), one at a time and in the combinations that give the floor.

    inkling2_decode_stages.py --model DIR [--steps 40]                (gpuq only)

Attention stages: short convolutions (sconv), head preparation (norms, l2 clips, log scaling), the banded relative mask, the SDPA call, the output
gating. MoE stages: the routing, the expert matmuls. Others: attention residual mixing, message controllers. The stand-in's own cost is a few tiny
elementwise ops, so a stage's saving is its cost minus that."""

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

    D = L.Attention

    def tiny(a):
        return a.reshape(-1)[:1].astype(mx.float32) * 0.0

    def sconv(self, x, *args, **kw):
        return x + tiny(x[..., :1]).astype(x.dtype)

    def prepare(self, x, k, v):
        b, length, _ = x.shape
        q = self._project(self.q_proj, x).reshape(
            b, length, self.n_heads, self.head_dim
        )
        r = self._project(self.r_proj, x).reshape(
            b, length, self.n_heads, self.config.d_rel
        )
        return (
            q,
            k.reshape(b, length, self.n_kv, self.head_dim),
            v.reshape(b, length, self.n_kv, self.head_dim),
            r,
        )

    def mask(
        r, rel_proj, offset, size, sliding, extent, left_padding=None, shape_ref=None
    ):
        return mx.zeros(
            (shape_ref.shape[0], r.shape[2], r.shape[1], size), r.dtype
        ) + tiny(r).astype(r.dtype)

    def sdpa(q, k, v, scale=None, mask=None, **kw):
        return (
            q
            + (
                k[:, :1, :1, :] + v[:, :1, :1, :] + mask[:, :1, :1, :1].astype(k.dtype)
            ).astype(q.dtype)
            * 0
        )

    def experts(self, x, indices):
        return mx.broadcast_to(x[..., None, :], (*indices.shape, x.shape[-1])) + tiny(
            indices
        ).astype(x.dtype)

    def controllers(self, x, message):
        return x + 0.0 * message

    def residual(self, blocks, partial):
        nq = 1 if self.query.ndim == 1 else self.query.shape[0]
        return mx.broadcast_to(
            partial[..., None, :] + 0.0 * blocks[0][..., None, :],
            (*partial.shape[:-1], nq, partial.shape[-1]),
        )

    stages = {
        "sconv": [
            (L.ShortConvolution, "__call__", sconv),
            (L.DynamicShortConvolution, "__call__", sconv),
        ],
        "head prep": [(D, "_prepare_heads", prepare)],
        "mask": [(L, "banded_additive_mask", mask)],
        "sdpa": [(mx.fast, "scaled_dot_product_attention", sdpa)],
        "experts": [(L.SwitchGLU, "__call__", experts)],
        "controllers": [(L.MessageController, "__call__", controllers)],
        "residual": [(L.AttentionResidual, "__call__", residual)],
    }
    variants = {"plain": ()}
    for k in stages:
        variants[k] = (k,)
    variants["attention (sconv+prep+mask+sdpa)"] = (
        "sconv",
        "head prep",
        "mask",
        "sdpa",
    )
    variants["everything"] = tuple(stages)
    base = None
    for name, keys in variants.items():
        saved = []
        for key in keys:
            for owner, attr, fn in stages[key]:
                saved.append((owner, attr, getattr(owner, attr)))
                setattr(owner, attr, fn)
        try:
            t = step_time()
        finally:
            for owner, attr, orig in reversed(saved):
                setattr(owner, attr, orig)
        base = base or t
        print(
            f"STAGE {name}: {t * 1e3:.2f} ms/step ({1 / t:.1f} tok/s), saves {(base - t) * 1e3:+.2f} ms",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
