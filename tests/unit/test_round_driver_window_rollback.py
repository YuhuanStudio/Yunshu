"""Round driver, generic layer: a decode window rolls back through cache transactions, not only ``trim``.

DeepSeek-V4 and GLM-5.3 carry caches that ``trim`` cannot cut: a sliding window that has wrapped, pooled
(compressed) KV, recurrent state. mlx-vlm's ``start_speculative_cache`` makes each of them rollback-able
(``SpeculativeCacheTransaction``); the generic layer opens one per row whose window may be rejected and commits
the kept prefix. The tiny LM below keeps a REAL ``RotatingKVCache`` that wraps mid-reply: before the
transaction a row whose window would wrap decoded plain (``_trimmable`` false); now windows keep running and
the tokens equal the plain loop.
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_vlm")

from test_round_driver_generic import (  # noqa: E402
    DIM,
    HEADS,
    LOG,
    TinyLM,
    _first,
    _Out,
    cpu_and_clear_log,  # noqa: F401  (autouse fixture)
    make,
    prompt,
    reference,
    run,
    tokens,
)
from test_round_driver_ngram import handle, req  # noqa: E402

from yunshu_engine.round_driver import generic  # noqa: E402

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

        flat = [(i, n, p) for i, b in enumerate(self.blocks) for n, p in tree_flatten(b.parameters())]
        keys = mx.random.split(mx.random.key(1000 + seed), len(flat))
        for k, (i, n, p) in zip(keys, flat, strict=True):
            bound = p.shape[-1] ** -0.5
            target = self.blocks[i]
            *path, leaf = n.split(".")
            for part in path:
                target = getattr(target, part)
            setattr(target, leaf, mx.random.uniform(-bound, bound, p.shape, key=k))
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


def _windows_after_wrap():
    return [
        c
        for c in LOG
        if 1 < c["T"] <= 6
        and c["keep"] is None
        and c["n"] is None
        and c["offset"] >= WINDOW
    ]


def test_windows_keep_running_after_the_sliding_window_wrapped():
    lm = SlidingLM()
    ids = prompt(12)
    h = handle()
    out = run(make(lm), [req(lm, ids, 90, h)])
    assert tokens(out, h) == reference(lm, ids, 90)
    assert h.stats.spec_accepted > 0
    assert _windows_after_wrap(), (
        "no verify window ran once the sliding window had wrapped"
    )


def test_rejected_windows_leave_the_rotating_cache_as_plain_decode_does():
    lm = SlidingLM()
    ids = prompt(12)
    d = make(lm)
    h = handle()
    out = run(d, [req(lm, ids, 70, h)])
    # the reply after many rejected tails equals the plain loop token for token (cache content included)
    assert tokens(out, h) == reference(lm, ids, 70)
    assert h.stats.spec_drafted > h.stats.spec_accepted, "no draft was ever rejected"


def test_can_trim_means_every_cache_can_roll_back():
    from mlx_vlm.models import cache as vc

    class Pool(vc.PoolingCache):
        pass

    wrapped = vc.RotatingKVCache(max_size=8, keep=0)
    wrapped.update_and_fetch(mx.zeros((1, 1, 20, 4)), mx.zeros((1, 1, 20, 4)))
    assert not generic._trimmable(wrapped, 2)  # trim alone cannot cut a wrapped window
    assert generic.rolls_back(wrapped, 2)  # the transaction can
    assert generic.rolls_back(vc.CacheList(vc.KVCache(), vc.PoolingCache(4)), 5)
    assert generic.rolls_back(vc.ArraysCache(size=2), 5)


def test_sliding_lm_weights_do_not_depend_on_the_process_wide_rng():
    from mlx.utils import tree_flatten

    a = SlidingLM()
    mx.random.uniform(shape=(7,))  # whatever else draws from the global state between two constructions
    b = SlidingLM()
    for (na, pa), (nb, pb) in zip(tree_flatten(a.blocks[0].parameters()), tree_flatten(b.blocks[0].parameters()), strict=True):
        assert na == nb and bool(mx.all(pa == pb)), na
