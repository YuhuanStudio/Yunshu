"""Shared helpers of test_round_driver_generic.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

nn = pytest.importorskip("mlx.nn")

from tests.support.driver_layers import layer  # noqa: E402
from yunshu_engine.round_driver import driver as drv  # noqa: E402
from yunshu_engine.round_driver import generic  # noqa: E402

VOCAB, DIM, HEADS, DEPTH = 64, 32, 2, 2

LOG: list[dict] = []


@pytest.fixture(autouse=True)
def cpu_and_clear_log():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    LOG.clear()
    yield
    mx.set_default_device(previous)


def _first(x):
    """An int, or the first element of an array."""
    return int(mx.array(x).reshape(-1)[0])


class _Out:
    def __init__(self, logits):
        self.logits = logits


class _Block(nn.Module):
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
        offset = cache.offset  # an int, or [B] row positions of a batch cache
        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        k, v = cache.update_and_fetch(k, v)
        mask = None
        if hasattr(
            cache, "left_padding"
        ):  # batch cache, one token a row: hide the left padding
            ok = mx.arange(k.shape[2])[None, :] >= cache.left_padding[:, None]
            causal = mx.arange(k.shape[2])[None, :] <= (
                mx.arange(T)[:, None] + k.shape[2] - T
            )
            mask = mx.where(ok[:, None, :] & causal[None], 0.0, -1e9)[:, None]
        elif T > 1:
            rows = mx.arange(T)[:, None] + offset
            cols = mx.arange(offset + T)[None, :]
            mask = mx.where(cols <= rows, 0.0, -1e9)
        a = mx.fast.scaled_dot_product_attention(
            q, k, v, scale=self.hd**-0.5, mask=mask
        )
        x = x + self.o(a.transpose(0, 2, 1, 3).reshape(B, T, DIM))
        return x + self.ff(mx.fast.rms_norm(x, None, 1e-6))


class TinyLM(nn.Module):
    """The upstream language-model call on random weights (no ``make_cache``: the default KVCache)."""

    stateful = False

    def __init__(self, seed: int = 0):
        super().__init__()
        mx.random.seed(seed)
        self.embed = nn.Embedding(VOCAB, DIM)
        self.blocks = [_Block() for _ in range(DEPTH)]
        if self.stateful:
            self._rope_deltas = None
            self._position_ids = None
        mx.eval(self.parameters())

    @property
    def layers(self):
        return self.blocks

    def __call__(
        self,
        inputs,
        inputs_embeds=None,
        cache=None,
        n_to_process=None,
        logits_to_keep=None,
        rope_deltas=None,
        **kwargs,
    ):
        T = inputs.shape[1]
        LOG.append(
            dict(
                T=T,
                n=n_to_process,
                keep=logits_to_keep,
                B=inputs.shape[0],
                offset=_first(cache[0].offset),
                rope=None if rope_deltas is None else rope_deltas.reshape(-1).tolist(),
                state=_first(self._rope_deltas)
                if self.stateful and self._rope_deltas is not None
                else None,
                extra=sorted(kwargs),
            )
        )
        shift = 0.0
        if self.stateful:
            # mRoPE-like: the offsets come from the call's kwarg, else (a later prompt span) from the
            # model's own state, set by the first call of a row; the maths depends on them
            if rope_deltas is not None:
                self._rope_deltas = rope_deltas
            elif _first(cache[0].offset) == 0:
                self._rope_deltas = mx.array([[T + 100 * int(inputs[0, 0])]])
            if self._rope_deltas is not None:
                shift = self._rope_deltas.reshape(-1, 1, 1).astype(mx.float32) * 1e-3
        x = self.embed(inputs) if inputs_embeds is None else inputs_embeds
        x = x + shift
        for block, c in zip(self.blocks, cache, strict=True):
            x = block(x, c)
        pre = x
        x = mx.fast.rms_norm(x, None, 1e-6)
        if logits_to_keep is not None:
            x = x[:, -logits_to_keep:]
        out = _Out(self.embed.as_linear(x))
        if kwargs.get(
            "return_hidden"
        ):  # mlx-vlm: the last decoder output, before the final norm
            out.hidden_states = [pre]
        return out

    def speculative_draft_hidden(self, hidden):
        return mx.fast.rms_norm(hidden, None, 1e-6)


def prompt_kwargs(lm, ids, **extra):
    return {"inputs_embeds": lm.embed(mx.array(ids, dtype=mx.int32))[None], **extra}


def request(lm, ids, n=8, handle=None, **kw):
    return drv.Request(
        ids,
        n,
        handle=handle if handle is not None else tuple(ids[:2]),
        prompt_kwargs=prompt_kwargs(lm, ids),
        draft=False,
        **kw,
    )


def make(lm, chunk=8, **kw):
    kw.setdefault("stop_tokens", set())
    return drv.RoundDriver(lm, layer=layer("generic", lm), chunk=chunk, **kw)


def run(d, reqs, *, join_at=None, drop=None):
    """Drive ``d`` to idle; ``reqs`` start together or each at its step in ``join_at``."""
    join_at = join_at or {}
    out = {}
    pending = list(reqs)
    for r in list(pending):
        if r.handle not in join_at:
            d.add(r)
            pending.remove(r)
    steps = 0
    while d.busy() or pending:
        for r in list(pending):
            if join_at.get(r.handle, 0) <= steps:
                d.add(r)
                pending.remove(r)
        for e in d.step():
            out.setdefault(e.handle, []).append(e)
        steps += 1
        if drop and steps == drop[1]:
            d.remove(drop[0])
        assert steps < 500
    return out


def tokens(out, handle):
    return [e.token for e in out[handle]]


def prompt(n, salt=1):
    return [4 + (salt * 7 + 5 * i) % (VOCAB - 4) for i in range(n)]


def reference(lm, ids, n):
    """Greedy continuation by plain calls: full prompt once, then one token a call."""
    cache = generic.new_cache(lm)
    out = lm(mx.array(ids)[None], cache=cache).logits[0, -1]
    got = []
    for _ in range(n):
        t = int(mx.argmax(out - mx.logsumexp(out)))
        got.append(t)
        out = lm(mx.array([[t]]), cache=cache).logits[0, -1]
    return got


def _params(seed=None):
    from yunshu_engine.batch_runner import RowParams

    return RowParams(temperature=1.0, top_p=1.0, top_k=0, min_p=0.0, seed=seed)


class _ForcedGuide:
    """A token grammar with singleton masks, including checkpointed lookahead."""

    from yunshu_engine.constrained_spec import ConstraintGuide

    plan = ConstraintGuide.plan
    words = (VOCAB + 31) // 32
    constrained = True

    def __init__(self, tokens, vocab=VOCAB):
        self.words = (vocab + 31) // 32
        self.tokens = tokens
        self.at = 0
        self.fault = None

    def arms(self, token):
        return False

    def checkpoint(self):
        return self.at

    def restore(self, cp):
        self.at = cp

    def mask(self):
        import numpy as np

        mask = np.zeros(self.words, dtype=np.int32)
        token = self.tokens[min(self.at, len(self.tokens) - 1)]
        mask[token // 32] = 1 << (token % 32)
        return mask

    def feed(self, token):
        assert token == self.tokens[min(self.at, len(self.tokens) - 1)]
        self.at += 1
        return True
