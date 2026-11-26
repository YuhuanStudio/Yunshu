"""Round driver, generic layer: APC entries after speculative windows equal the plain run's.

A request that decodes through n-gram windows (some accepted, many rejected: cache rollback by trim or by
cache transactions on a wrapped sliding window) must leave the same APC entries as the same request with
speculation off: the same token keys and bitwise-equal cache state, and a follow-up that hits the stored
reply cache must generate the tokens of a cold run. A tiny real ``RotatingKVCache`` that wraps mid-reply
stands in for sliding-window families.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from tests.support.round_driver_generic_support import cpu_and_clear_log  # noqa: F401,F811

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")
pytest.importorskip("mlx_vlm")

from tests.support.round_driver_generic_support import (  # noqa: E402
    _Out,
    make,
    prompt,
    reference,
    run,
    tokens,
)
from tests.support.round_driver_ngram_support import handle, req  # noqa: E402
from tests.support.round_driver_window_rollback_support import WINDOW, SlidingLM  # noqa: E402
from tests.support.window_rollback_fuzz_support import (  # noqa: E402
    Block,
    Net,
    _rms,
    make_cache,
    pick_cfg,
)
from yunshu_engine.apc_manager import YunshuAPCManager  # noqa: E402
from yunshu_engine.round_driver import generic  # noqa: E402


def _manager():
    return YunshuAPCManager(
        num_blocks=64,
        block_size=4,
        overrides={
            "memory_max_gb": 1,
            "checkpoint_entries": 8,
            "checkpoint_interval_tokens": 8,
        },
    )


def _bits(c) -> tuple:
    """Everything a cache stores, as bytes: its arrays (state and raw buffers) and its integer metadata."""
    parts = [type(c).__name__]
    subs = getattr(c, "caches", None)
    if subs:
        return (type(c).__name__, *[_bits(s) for s in subs])
    for a in list(getattr(c, "state", None) or []) + [
        getattr(c, "keys", None),
        getattr(c, "values", None),
    ]:
        if a is not None:
            parts.append(
                (tuple(a.shape), str(a.dtype), np.array(a.astype(mx.float32)).tobytes())
            )
    parts.append(repr(getattr(c, "meta_state", None)))
    parts.append(
        repr(getattr(c, "offset", None))
        if isinstance(getattr(c, "offset", None), int)
        else ""
    )
    return tuple(parts)


class Session:
    """A driver on a real APC manager: records every entry stored (tokens, bits of the stored state)."""

    def __init__(self, lm, chunk=8):
        self.mgr = _manager()
        self.stored: list[tuple] = []
        store = self.mgr.store_exact_cache

        def spy(token_ids, prompt_cache, **kw):
            self.stored.append(
                (tuple(map(int, token_ids)), tuple(_bits(c) for c in prompt_cache))
            )
            return store(token_ids, prompt_cache, **kw)

        self.mgr.store_exact_cache = spy
        self.d = make(lm, chunk=chunk, apc=self.mgr)
        self.d.finish_hook = self._hook

    def _hook(self, row) -> bool:
        """The runner's own reply-tail store (what the server runs when a driver row finishes)."""
        import threading

        from yunshu_engine.batch_runner import BatchRunner

        caches = list(row.cache)
        held = {int(c.offset) for c in caches if getattr(c, "keys", None) is not None}
        assert len(held) <= 1, held
        n = (
            held.pop() if held else len(row.context) - 1
        )  # every reply token but the last is in the cache
        job = row.req.handle
        job.ids, job.generated, job.apc_salt = (
            list(row.req.ids),
            list(row.context[len(row.req.ids) :]),
            row.salt,
        )
        runner = BatchRunner.__new__(BatchRunner)
        runner._lock, runner._pending, runner._executor = threading.Lock(), [], None
        runner._driver_store_decode(row)
        runner._flush_decode_cache()
        assert n == len(self.stored[-1][0]), (
            "the stored reply key is not the cache the row held"
        )
        return False

    def turn(self, lm, ids, n, ngram):
        h = handle()
        out = run(self.d, [req(lm, ids, n, h, ngram=ngram)])
        return tokens(out, h), h


class NetLM(nn.Module):
    """The fuzz network behind the upstream language-model call; ``kinds`` gives each layer's cache kind."""

    def __init__(self, kinds: tuple[str, ...], seed: int):
        super().__init__()
        rng = random.Random(seed)
        self.net = Net(kinds[0], pick_cfg(kinds[0], rng), seed)
        cfgs = [pick_cfg(k, rng) for k in kinds]
        self.net.blocks = [Block(k, c) for k, c in zip(kinds, cfgs, strict=True)]
        self.net.new_caches = lambda: [
            make_cache(k, c) for k, c in zip(kinds, cfgs, strict=True)
        ]
        mx.eval(self.net.parameters())
        self.embed = self.net.embed

    @property
    def layers(self):
        return self.net.blocks

    def make_cache(self):
        return self.net.new_caches()

    def __call__(
        self, inputs, inputs_embeds=None, cache=None, logits_to_keep=None, **kwargs
    ):
        x = self.embed(inputs) if inputs_embeds is None else inputs_embeds
        for block, c in zip(self.net.blocks, cache, strict=True):
            x = block(x, c)
        x = _rms(x)
        if logits_to_keep is not None:
            x = x[:, -logits_to_keep:]
        return _Out(self.embed.as_linear(x))


def _grid(stored):
    """Entries the prefill wrote (the reply-tail store is the last one)."""
    return stored[:-1]


MIXES = [
    ("rot",),
    ("rot", "kv"),
    ("rot", "pool"),
    ("rot", "arr"),
    ("rot", "pool", "arr", "kv"),
    ("pool", "arr"),
]


def _ids(seed):
    return [4 + (5 * i + seed) % 40 for i in range(14)]


def _both(lm, ids, n):
    plain, spec = Session(lm), Session(lm)
    t_plain, _ = plain.turn(lm, ids, n, ngram=False)
    t_spec, h = spec.turn(lm, ids, n, ngram=True)
    assert t_plain == t_spec, "speculation changed the reply"
    assert h.stats.spec_accepted > 0, "no window was ever accepted"
    return plain, spec, h


@pytest.mark.parametrize("mix", MIXES, ids="+".join)
@pytest.mark.parametrize("seed", range(6))
def test_apc_entries_after_speculative_windows_equal_the_plain_runs(mix, seed):
    lm = NetLM(
        mix, seed
    )  # row-invariant arithmetic: a window and one-token decode write the same bits
    plain, spec, _ = _both(lm, _ids(seed), 50)
    assert [k for k, _ in spec.stored] == [
        k for k, _ in plain.stored
    ]  # same token keys
    assert (
        spec.stored == plain.stored
    )  # bitwise-equal stored state, ring layouts and pooled remainders included


def test_the_rejected_windows_case_is_covered():
    """At least one case in the matrix rejects drafts (else the equality above would not test a rollback)."""
    rejected = 0
    for mix in MIXES:
        for seed in range(6):
            lm = NetLM(mix, seed)
            _, _, h = _both(lm, _ids(seed), 50)
            rejected += h.stats.spec_drafted - h.stats.spec_accepted
    assert rejected > 0


@pytest.mark.parametrize("ngram", [False, True])
def test_follow_up_hitting_the_reply_cache_equals_a_cold_run(ngram):
    lm = SlidingLM()
    ids = prompt(12)
    s = Session(lm)
    reply, _ = s.turn(lm, ids, 60, ngram=ngram)
    follow = (
        ids + reply[:-1] + [9, 11, 13, 17, 19]
    )  # the cache holds every reply token but the last
    cold = Session(lm)
    want, _ = cold.turn(lm, follow, 40, ngram=ngram)
    before = s.mgr.stats.restored_tokens
    got, _ = s.turn(lm, follow, 40, ngram=ngram)
    assert s.mgr.stats.restored_tokens - before >= len(ids) + len(reply) - 1, (
        "no hit on the reply cache"
    )
    assert got == want == reference(lm, follow, 40)
    assert len(ids) + len(reply) > WINDOW


def test_canonical_ring_is_idempotent_and_keeps_what_decode_attends():
    from mlx_vlm.models import cache as vc

    for keep in (0, 2):
        c = vc.RotatingKVCache(max_size=8, keep=keep)
        for t in range(25):  # one token at a time: a wrapped ring
            kv = mx.full((1, 1, 1, 2), float(t))
            c.update_and_fetch(kv, kv)
        k, _ = generic.canonical_reply_cache([c])[0].state
        order = k[0, 0, :, 0].tolist()
        assert order == [
            *range(keep),
            *range(25 - (8 - keep), 25),
        ]  # sinks, then the window in time order
        once = generic.canonical_reply_cache([c])[0]
        assert (
            generic.canonical_reply_cache([once])[0].state[0].tolist()
            == once.state[0].tolist()
        )
        assert (once.offset, once._idx) == (25, 8)
