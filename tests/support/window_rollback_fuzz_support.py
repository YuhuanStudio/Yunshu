"""Shared helpers of test_window_rollback_fuzz.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

import random

import pytest

mx = pytest.importorskip("mlx.core")

nn = pytest.importorskip("mlx.nn")

from mlx_vlm.models import cache as vc  # noqa: E402

VOCAB, DIM, HEADS, DEPTH = 48, 32, 2, 2

HD = DIM // HEADS


def make_cache(kind: str, cfg: dict):
    if kind == "kv":
        return vc.KVCache()
    if kind == "rot":
        return vc.RotatingKVCache(max_size=cfg["size"], keep=cfg["keep"])
    if kind == "pool":
        return vc.PoolingCache(ratio=cfg["ratio"])
    return vc.ArraysCache(size=1)


def pick_cfg(kind: str, rng: random.Random) -> dict:
    if kind == "rot":
        size = rng.choice([4, 5, 6, 8, 12])
        keep = min(rng.choice([0, 0, 1, 2]), size - 2)
        return {"size": size, "keep": keep}
    if kind == "pool":
        return {"ratio": rng.choice([2, 3, 4])}
    return {}


def _rms(x):
    return mx.fast.rms_norm(x, None, 1e-6)


def visible_at(kind: str, cfg: dict, kp: float, qp: int) -> bool:
    """Decode semantics: a key at absolute position kp is attended by the query at qp."""
    if kp > qp:
        return False
    if kind != "rot":
        return True
    size, keep = cfg["size"], cfg["keep"]
    # nothing evicted yet, or a kept sink, or inside the last size-keep positions
    return qp + 1 <= size or kp < keep or qp - kp < size - keep


class Block(nn.Module):
    """Every projection and attention query is computed one token at a time, and attention reads exactly the
    visible keys in position order. A window and a one-token decode therefore run the same arithmetic on the
    same inputs; the only thing that differs between them is how the cache is written and read back."""

    def __init__(self, kind: str, cfg: dict):
        super().__init__()
        self.kind, self.cfg = kind, cfg
        self.qkv = nn.Linear(DIM, 3 * DIM, bias=False)
        self.o = nn.Linear(DIM, DIM, bias=False)
        self.rope = nn.RoPE(HD)
        self.wk = nn.Linear(DIM, DIM, bias=False)
        self.wg = nn.Linear(DIM, DIM, bias=False)
        self.wq = nn.Linear(DIM, DIM, bias=False)
        self.wh = nn.Linear(DIM, DIM, bias=False)
        self.wx = nn.Linear(DIM, DIM, bias=False)

    def __call__(self, x, cache):
        if self.kind == "arr":
            return self._recurrent(x, cache)
        if self.kind == "pool":
            return self._pooled(x, cache)
        return self._attend(x, cache)

    def _visible(self, kp: float, qp: int) -> bool:
        return visible_at(self.kind, self.cfg, kp, qp)

    def _attend(self, x, c):
        T = x.shape[1]
        before = int(c.offset)
        qs, ks, vs = [], [], []
        for t in range(T):
            q, k, v = mx.split(self.qkv(_rms(x[:, t : t + 1])), 3, axis=-1)
            q, k, v = (
                u.reshape(1, 1, HEADS, HD).transpose(0, 2, 1, 3) for u in (q, k, v)
            )
            q, k = self.rope(q, offset=before + t), self.rope(k, offset=before + t)
            # the absolute position rides along as one extra key channel, so the mask does not depend on the
            # physical layout the cache returns
            chan = mx.full((1, HEADS, 1, 1), float(before + t), dtype=mx.float32)
            qs.append(q)
            ks.append(mx.concatenate([k, chan], axis=-1))
            vs.append(v)
        k_all, v_all = c.update_and_fetch(
            mx.concatenate(ks, axis=2), mx.concatenate(vs, axis=2)
        )
        kpos = k_all[0, 0, :, HD].tolist()
        order = sorted(range(len(kpos)), key=lambda j: kpos[j])
        outs = []
        for t in range(T):
            sel = [j for j in order if self._visible(kpos[j], before + t)]
            idx = mx.array(sel, dtype=mx.int32)
            a = mx.fast.scaled_dot_product_attention(
                qs[t], k_all[:, :, idx, :HD], v_all[:, :, idx], scale=HD**-0.5
            )
            outs.append(self.o(a.transpose(0, 2, 1, 3).reshape(1, 1, DIM)))
        return x + mx.concatenate(outs, axis=1)

    def _pooled(self, x, c):
        """Compressed KV: complete ratio-windows are pooled by a gated softmax; query at p attends the
        (p+1)//ratio pooled entries, in order (the pool is causal: a window is pooled once it is complete)."""
        T = x.shape[1]
        before = int(c.offset) * c.ratio + int(c.remainder)  # tokens already cached
        hs = [_rms(x[:, t : t + 1]) for t in range(T)]
        kv = mx.concatenate([self.wk(h) for h in hs], axis=1)
        gate = mx.concatenate([self.wg(h) for h in hs], axis=1)
        r_kv, r_gate, _ = c.accumulate_windows(kv, gate, before)
        nw = r_kv.shape[1] // c.ratio
        if nw:
            kvw = r_kv.reshape(1, nw, c.ratio, DIM)
            gw = r_gate.reshape(1, nw, c.ratio, DIM)
            px = (kvw * mx.softmax(gw, axis=2)).sum(axis=2)
        else:
            px = mx.zeros((1, 0, DIM), dtype=x.dtype)
        pooled = c.update_and_fetch(px)
        outs = []
        for t in range(T):
            n = (before + t + 1) // c.ratio
            if n == 0:
                outs.append(mx.zeros((1, 1, DIM), dtype=x.dtype))
                continue
            q = self.wq(hs[t])
            scores = (q @ pooled[:, :n].transpose(0, 2, 1)) * DIM**-0.5
            outs.append(self.o(mx.softmax(scores, axis=-1) @ pooled[:, :n]))
        return x + mx.concatenate(outs, axis=1)

    def _recurrent(self, x, c):
        """A gated recurrence, one token at a time, with its per-token states handed to the cache."""
        B, T, _ = x.shape

        def update(state, steps):
            h = mx.zeros((B, DIM)) if state is None else state
            outs, mids = [], []
            for t in range(T):
                h = mx.tanh(self.wh(h) + self.wx(x[:, t]))
                outs.append(h[:, None])
                if steps is not None and t < T - 1:
                    mids.append(h[:, None])
            mid = mx.concatenate(mids, axis=1) if mids else None
            return mx.concatenate(outs, axis=1), h, mid

        out, _ = c.update_recurrent(0, T, update)
        return x + out


class Net(nn.Module):
    def __init__(self, kind: str, cfg: dict, seed: int):
        super().__init__()
        mx.random.seed(seed)
        self.kind, self.cfg = kind, cfg
        self.embed = nn.Embedding(VOCAB, DIM)
        self.blocks = [Block(kind, cfg) for _ in range(DEPTH)]
        mx.eval(self.parameters())

    def new_caches(self) -> list:
        return [make_cache(self.kind, self.cfg) for _ in self.blocks]

    def __call__(self, ids: list[int], caches: list):
        x = self.embed(mx.array([ids], dtype=mx.int32))
        for block, c in zip(self.blocks, caches, strict=True):
            x = block(x, c)
        return self.embed.as_linear(_rms(x))
