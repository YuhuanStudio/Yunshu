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

from tests.support.window_rollback_fuzz_support import (  # noqa: F401,F811
    HD,
    VOCAB,
    Net,
    make_cache,
    mx,
    pick_cfg,
    visible_at,
)

np = pytest.importorskip("numpy")
pytest.importorskip("mlx_vlm")

from mlx_vlm.speculative.cache_state import start_speculative_cache  # noqa: E402

from yunshu_engine.round_driver import generic  # noqa: E402

KINDS = ("kv", "rot", "pool", "arr")
SEEDS = range(50)  # 4 kinds x 50 seeds = 200 random cases
NEG = -1e9


@pytest.fixture(autouse=True)
def cpu():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(previous)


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
