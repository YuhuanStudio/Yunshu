"""Round driver, generic layer: a rejected decode window rolls back to what plain one-token decoding leaves.

Seeded fuzz over the cache kinds the generic layer serves through ``start_speculative_cache``
(``generic.rolls_back``): a plain ``KVCache``, a ``RotatingKVCache`` sliding window (random size and keep,
so windows wrap), a ``PoolingCache`` (pooled / compressed KV, random ratio) and an ``ArraysCache`` carrying
recurrent state through ``update_recurrent``. Each case prefills, then runs windows of T in 2..8 tokens of
which a random prefix k in 1..T is kept (or the whole window is aborted), and the rest is rejected. After
every window the state of every layer (``state``, ``meta_state``, ``offset``, ``remainder``) and the logits
of the next one-token forward must be bitwise identical to a reference that only ever decoded the accepted
tokens one at a time. A sabotaged reference must be caught, so the comparison is known to be sensitive.

The model is a tiny random network on the CPU device. Attention keys carry their absolute position as an
extra channel, so the causal / sliding-window mask is computed from positions and does not depend on the
physical layout a cache happens to return.
"""

from __future__ import annotations

import random

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
np = pytest.importorskip("numpy")
pytest.importorskip("mlx_vlm")

from mlx_vlm.models import cache as vc  # noqa: E402
from mlx_vlm.speculative.cache_state import start_speculative_cache  # noqa: E402

from yunshu_engine.round_driver import generic  # noqa: E402

VOCAB, DIM, HEADS, DEPTH = 48, 32, 2, 2
HD = DIM // HEADS
KINDS = ("kv", "rot", "pool", "arr")
SEEDS = range(50)  # 4 kinds x 50 seeds = 200 random cases
NEG = -1e9


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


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


def _bits(a):
    if a is None:
        return None
    if isinstance(a, mx.array):
        return (tuple(a.shape), str(a.dtype), np.array(a).tobytes())
    return repr(a)


def _int_or_none(v):
    return int(v) if isinstance(v, (int, np.integer)) else None


def cache_bits(c, kind: str, cfg: dict) -> tuple:
    if kind == "rot":
        # A window's physical buffer is temporal order (concatenated) while plain decode keeps a ring, so the raw
        # arrays differ by layout. What must match is what the next decode attends: the entries visible to the
        # next query, by position, bit for bit, plus the offset.
        keys, values = c.state
        if keys is None:
            return ((), _int_or_none(c.offset))
        items = []
        for j, p in enumerate(np.array(keys[0, 0, :, HD]).tolist()):
            if visible_at(kind, cfg, p, int(c.offset)):
                items.append((p, _bits(keys[:, :, j, :HD]), _bits(values[:, :, j, :])))
        return (tuple(sorted(items)), _int_or_none(c.offset))
    st = c.state
    items = st if isinstance(st, (list, tuple)) else [st]
    return (
        tuple(_bits(a) for a in items),
        repr(c.meta_state),
        _int_or_none(getattr(c, "offset", None)),
        _int_or_none(getattr(c, "remainder", None)),
    )


def _maxdiff(a, b) -> str:
    if not (isinstance(a, mx.array) and isinstance(b, mx.array)) or a.shape != b.shape:
        return "shape/type"
    return f"{float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))):.3g}"


def assert_same(
    win: list, ref: list, logits_w, logits_r, where: str, kind: str, cfg: dict
) -> None:
    if _bits(logits_w) != _bits(logits_r):
        raise AssertionError(
            f"{where}: next forward logits differ (max abs {_maxdiff(logits_w, logits_r)})"
        )
    for i, (w, r) in enumerate(zip(win, ref, strict=True)):
        bw, br = cache_bits(w, kind, cfg), cache_bits(r, kind, cfg)
        if bw == br:
            continue
        fields = (
            ["visible entries"]
            if kind == "rot"
            else [
                n
                for n, x, y in zip(
                    ("state", "meta", "offset", "remainder"),
                    bw[1:],
                    br[1:],
                    strict=False,
                )
                if x != y
            ]
        )
        st = w.state if isinstance(w.state, (list, tuple)) else [w.state]
        rt = r.state if isinstance(r.state, (list, tuple)) else [r.state]
        diffs = [
            _maxdiff(x, y)
            for x, y in zip(st, rt, strict=False)
            if x is not None and y is not None
        ]
        raise AssertionError(
            f"{where}: layer {i} ({type(w).__name__}) differs in {fields or ['state']}; "
            f"state max abs per array {diffs}"
        )


def run_case(kind: str, seed: int, *, sabotage: bool = False) -> dict:
    """One random sequence. ``sabotage`` makes the reference drop one accepted token (must be caught)."""
    rng = random.Random(f"{kind}-{seed}")
    cfg = pick_cfg(kind, rng)
    net = Net(kind, cfg, seed)
    win, ref = net.new_caches(), net.new_caches()
    stats = {"txn": 0, "trim": 0, "abort": 0, "windows": 0}

    prompt = [rng.randrange(VOCAB) for _ in range(rng.randint(1, 10))]
    assert_same(
        win,
        ref,
        net(prompt, win),
        net(prompt, ref),
        f"{kind} {seed} prefill",
        kind,
        cfg,
    )

    for w in range(rng.randint(6, 12)):
        T = rng.randint(2, 8)
        window = [rng.randrange(VOCAB) for _ in range(T)]
        forced = rng.random() < 0.5
        use_txn = forced or not all(generic._trimmable(c, T) for c in win)
        txn = start_speculative_cache(win, T) if use_txn else None
        net(window, win)
        abort = use_txn and rng.random() < 0.15
        k = 0 if abort else rng.randint(1, T)
        where = f"{kind} seed={seed} window={w} T={T} k={k} mode={'txn' if use_txn else 'trim'}"
        if abort:
            txn.abort()
            stats["abort"] += 1
        elif use_txn:
            txn.commit([k])
            stats["txn"] += 1
        else:
            if k < T:
                for c in win:
                    c.trim(T - k)
            stats["trim"] += 1
        kept = k - 1 if sabotage and k > 1 else k
        for t in window[:kept]:
            net([t], ref)
        nxt = [rng.randrange(VOCAB)]
        assert_same(win, ref, net(nxt, win), net(nxt, ref), where, kind, cfg)
        stats["windows"] += 1

    stats["final_offset"] = _int_or_none(getattr(win[0], "offset", None))
    stats["cfg"] = cfg
    return stats


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("kind", KINDS)
def test_window_rollback_matches_plain_decode(kind, seed):
    stats = run_case(kind, seed)
    assert stats["windows"] >= 6
    if kind == "rot":
        # the sliding window must actually have wrapped, or the case proves nothing about wrapping
        assert stats["final_offset"] > stats["cfg"]["size"]
    if kind == "pool":
        assert stats["final_offset"] > 0, "no complete pooling window was ever formed"


@pytest.mark.parametrize("kind", KINDS)
def test_sabotaged_reference_is_caught(kind):
    """The comparison is sensitive: a reference that drops one accepted token must mismatch."""
    with pytest.raises(AssertionError):
        for seed in range(5):
            run_case(kind, seed, sabotage=True)


def test_every_fuzzed_kind_is_rollback_capable():
    cfg = {"size": 6, "keep": 1, "ratio": 2}
    for kind in KINDS:
        cache = [make_cache(kind, cfg)]
        assert generic.rolls_back(cache[0], 8), kind


def test_a_pooling_cache_window_never_takes_the_trim_path():
    """Repro (ratio 2, fresh cache): a 2-token window completes a pooled window and trim(1) only lowers the remainder,
    so the pooled window survives a rejected tail. ``_trimmable`` must be False so the window runs in a transaction."""
    net = Net("pool", {"ratio": 2}, 0)
    win = net.new_caches()
    assert not any(generic._trimmable(c, 2) for c in win)
    assert all(generic.rolls_back(c, 2) for c in win)
