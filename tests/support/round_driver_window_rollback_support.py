"""Shared helpers of test_round_driver_window_rollback.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

nn = pytest.importorskip("mlx.nn")

from tests.support.round_driver_generic_support import (  # noqa: E402
    DIM,
    HEADS,
    LOG,
    TinyLM,
    _first,
    _Out,
)

WINDOW = 16  # sliding window of the tiny model (the reply wraps it)


class _SlidingBlock(nn.Module):
    """Attention over a sliding window: key j of the returned buffer sits at absolute position
    ``before + T - L + j`` whatever the cache layout, a query sees the last ``WINDOW`` positions."""

    def __init__(self):
        super().__init__()
        self.hd = DIM // HEADS
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.o = nn.Linear(DIM, DIM, bias=False)
        self.ff = nn.Linear(DIM, DIM, bias=False)
        self.rope = nn.RoPE(self.hd)

    def __call__(self, x, cache):
        B, T, _ = x.shape
        q, k, v = mx.split(self.qkv(mx.fast.rms_norm(x, None, 1e-6)), 3, axis=-1)
        q, k, v = (
            t.reshape(B, T, HEADS, self.hd).transpose(0, 2, 1, 3) for t in (q, k, v)
        )
        before = int(cache.offset)
        q, k = self.rope(q, offset=before), self.rope(k, offset=before)
        k, v = cache.update_and_fetch(k, v)
        L = k.shape[2]
        kpos = before + T - L + mx.arange(L)[None, :]
        qpos = before + mx.arange(T)[:, None]
        ok = (kpos <= qpos) & (qpos - kpos < WINDOW)
        mask = mx.where(ok, 0.0, -1e9)
        a = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.hd**-0.5, mask=mask
        )
        x = x + self.o(a.transpose(0, 2, 1, 3).reshape(B, T, DIM))
        return x + self.ff(mx.fast.rms_norm(x, None, 1e-6))


class SlidingLM(TinyLM):
    """TinyLM whose every layer keeps a rotating (sliding-window) cache that wraps mid-reply."""

    def __init__(self, seed: int = 0):
        super().__init__(seed)
        self.blocks = [_SlidingBlock() for _ in self.blocks]
        # The blocks' own init draws from the process-wide RNG state, which a thread another test left running also advances (the 11-24
        # full-suite failure: a different model, so a reply where no draft was ever rejected). Re-draw every weight from explicit keys.
        from mlx.utils import tree_flatten

        flat = [
            (i, n, p)
            for i, b in enumerate(self.blocks)
            for n, p in tree_flatten(b.parameters())
        ]
        keys = mx.random.split(mx.random.key(1000 + seed), len(flat))
        for k, (i, n, p) in zip(keys, flat, strict=True):
            bound = p.shape[-1] ** -0.5
            target = self.blocks[i]
            *path, leaf = n.split(".")
            for part in path:
                target = getattr(target, part)
            setattr(target, leaf, mx.random.uniform(-bound, bound, p.shape, key=k))
        w = self.embed.weight  # the tied embedding is a draw from the global RNG too (a racing thread changed it)
        self.embed.weight = mx.random.normal(
            w.shape, key=mx.random.key(2000 + seed)
        ) * (w.shape[-1] ** -0.5)
        mx.eval(self.parameters())

    def make_cache(self):
        from mlx_vlm.models import cache as vc

        return [vc.RotatingKVCache(max_size=WINDOW, keep=0) for _ in self.blocks]

    def __call__(self, inputs, inputs_embeds=None, cache=None, **kwargs):
        LOG.append(
            dict(
                T=inputs.shape[1],
                n=kwargs.get("n_to_process"),
                keep=kwargs.get("logits_to_keep"),
                B=inputs.shape[0],
                offset=_first(cache[0].offset),
            )
        )
        x = self.embed(inputs) if inputs_embeds is None else inputs_embeds
        for block, c in zip(self.blocks, cache, strict=True):
            x = block(x, c)
        x = mx.fast.rms_norm(x, None, 1e-6)
        if kwargs.get("logits_to_keep") is not None:
            x = x[:, -kwargs["logits_to_keep"] :]
        return _Out(self.embed.as_linear(x))
