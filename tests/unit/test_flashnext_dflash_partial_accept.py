"""Flash-Next DFlash partial accept (GS-FNDF): a rejected draft leaves the row as decoding only the accepted tokens would.

``flashnext_dflash.py`` has its own step (``tx.commit`` of a cache transaction, not ``tree_commit``). The drafter's chain is
scripted (the oracle chain of ``test_round_driver_flashnext_dflash``: the tokens plain decode produces next, wrong at one
chosen depth), so the accepted length is chosen; everything after it is real: the packed verify, the accept walk, the
transaction commit and the drafter ring append. After every step a row's cache state (GDN state, QSA keys/values/indexer
keys and positions) is compared BITWISE with the real spec-off driver (``FlashNextBatch``, one token a step, the path the
identity gate compares against) at the same number of positions in the cache, and the drafter ring must hold only
committed positions; two rows in one packed batch reject at different depths (a leak across rows shows) and zero
acceptance every round must decode like plain.

History: a first version compared at equal ``generated`` counts (the two drivers differ by one fed position there) and
with the QSA index-block memo (``index_block_keys``, cleared by ``trim`` and rebuilt lazily); both failed on the test, not
on Flash-Next. With the comparison keyed by cache positions and the derived memo left out, the states are bit-identical
for every accept length: the verify kernels are row-invariant here, no tolerance is needed."""

# ruff: noqa: F811  (imported fixtures are used as test arguments)

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from tests.support.driver_layers import layer_for  # noqa: E402
from tests.support.round_driver_flashnext_dflash_support import dflash  # noqa: E402,F401
from tests.support.round_driver_flashnext_support import (  # noqa: E402, F401
    CHUNK,
    PROMPTS,
    cpu,
    fresh_replay_store,
    run,
    tiny,
)
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402

TOKENS = 14


def _eq(x, y):
    return x.shape == y.shape and bool(mx.array_equal(x, y).item())


def _live(cache):
    """The live state of one cache: arrays sliced to the cache's offset (a QSA buffer may keep stale rows past it)."""
    offset = getattr(cache, "offset", None)
    arrays = []
    state = cache.state
    if type(cache).__name__ == "QSAKVCache":
        state = state[
            :4
        ]  # keys, values, indexer keys, indexer positions; the index-block memo is derived and cleared by trim
    for a in state:
        if a is None:
            continue
        a = mx.array(a)
        if (
            type(cache).__name__ == "QSAKVCache"
            and a.ndim >= 3
            and offset is not None
            and a.shape[2] > int(offset)
        ):
            a = a[:, :, : int(offset)]
        arrays.append(a)
    return type(cache).__name__, arrays, None if offset is None else int(offset)


def _fed(row) -> int:
    """Positions the row's cache holds (a QSA cache's offset): the key two decodes are comparable at."""
    return max(
        int(c.offset) for c in row.cache if getattr(c, "offset", None) is not None
    )


def _snapshot(row):
    return dict(cache=[_live(c) for c in row.cache], fed=_fed(row))


def _same(got, want, where):
    assert len(got["cache"]) == len(want["cache"]), where
    for i, ((kind, ga, goff), (_, wa, woff)) in enumerate(
        zip(got["cache"], want["cache"], strict=True)
    ):
        assert goff == woff, (where, kind, i, "offset", goff, woff)
        assert len(ga) == len(wa), (
            where,
            kind,
            i,
            "state arrays",
            [a.shape for a in ga],
            [a.shape for a in wa],
        )
        for j, (x, y) in enumerate(zip(ga, wa, strict=True)):
            diff = None
            if x.shape == y.shape and mx.issubdtype(x.dtype, mx.floating):
                diff = float(
                    mx.max(mx.abs(x.astype(mx.float32) - y.astype(mx.float32))).item()
                )
            assert _eq(x, y), (
                where,
                kind,
                "cache",
                i,
                "array",
                j,
                str(x.dtype),
                "max abs diff",
                diff,
            )


def _plain_states(lm, ids):
    """positions fed to the cache -> snapshot of ``ids`` decoded by the real spec-off driver (``FlashNextBatch``, one token a step):
    the path the identity gate compares spec on against."""
    driver = RoundDriver(
        SimpleNamespace(language_model=lm),
        layer=layer_for(SimpleNamespace(language_model=lm)),
        drafter=None,
        plain_verify=True,
        stop_tokens=set(),
        chunk=CHUNK,
        max_draft=1,
    )
    driver.add(Request(ids, TOKENS, handle=0))
    states, tokens = {}, []
    for _ in range(200):
        if not driver.busy():
            break
        for e in driver.step():
            if e.token is not None:
                tokens.append(int(e.token))
        if driver.batch.rows:
            row = driver.batch.rows[0]
            states[_fed(row)] = _snapshot(row)
    return states, tokens


def _script_chain(monkeypatch, truths, accepts):
    """Chains that are what plain decode produces next, wrong at depth ``accepts[handle]`` (None: right everywhere)."""
    from yunshu_engine.arch.qwen4.flashnext_dflash import FlashNextDFlash, pack_draft

    def oracle(self, dh, anchor, row, generated=None):
        handle = row.req.handle
        n = row.generated if generated is None else generated
        future = (truths[handle][n : n + 15] + [0] * 15)[:15]
        at = accepts[handle]
        if at is not None:
            future[at] = (future[at] + 1) % 60
        return pack_draft(mx.array(future, dtype=mx.int32), mx.ones((len(future),)))

    monkeypatch.setattr(FlashNextDFlash, "_chain", oracle)


def _drive(lm, dflash, prompts, accepts, monkeypatch):
    refs = [_plain_states(lm, ids) for ids in prompts]
    truths = {i: refs[i][1] for i in range(len(prompts))}
    _script_chain(monkeypatch, truths, accepts)
    driver = RoundDriver(
        SimpleNamespace(language_model=lm),
        layer=layer_for(SimpleNamespace(language_model=lm)),
        dflash_drafter=dflash,
        stop_tokens=set(),
        chunk=CHUNK,
    )
    for i, ids in enumerate(prompts):
        driver.add(Request(ids, TOKENS, handle=i))
    out = {i: [] for i in range(len(prompts))}
    compared = {i: 0 for i in range(len(prompts))}
    ring_gap = {}
    for step in range(200):
        if not driver.busy():
            break
        for e in driver.step():
            if e.token is not None:
                out[e.handle].append(int(e.token))
        for row in driver.batch.rows:
            h = row.req.handle
            g = int(row.generated)
            ref = refs[h][0]
            fed = _fed(row)
            if fed in ref:
                _same(
                    _snapshot(row),
                    ref[fed],
                    (h, "fed", fed, "generated", g, "step", step),
                )
                compared[h] += 1
            ring = driver.dflash.rings[id(row)]
            # positions a plain step left in the stash (the ring catches up before it is next read) are committed ones too
            pos = int(ring.pos.item()) + sum(
                int(c.shape[1]) for c in driver.dflash._stash.get(id(row), [])
            )
            # (b) the drafter context holds only committed positions: its position is the committed count plus a constant
            ring_gap.setdefault(h, pos - g)
            assert pos - g == ring_gap[h], (h, "ring", pos, g)
            assert max(int(p) for p in ring.slot_pos.tolist()) < pos, (
                h,
                "a draft position entered the ring",
            )
    for i in range(len(prompts)):
        assert out[i] == truths[i], (i, "tokens")
        assert compared[i] >= 1, (i, "no step landed on a plain generated count")
    return compared


@pytest.mark.parametrize(
    "accept", [0, 1, 3, None], ids=["zero", "one", "three", "full"]
)
def test_lone_row_partial_accept_equals_plain_decode(tiny, dflash, monkeypatch, accept):
    lm, _ = tiny
    _drive(lm, dflash, [PROMPTS[0]], {0: accept}, monkeypatch)


@pytest.mark.parametrize(
    "pair",
    [(0, 3), (3, 0), (1, None), (None, 2)],
    ids=["0-3", "3-0", "1-full", "full-2"],
)
def test_packed_neighbours_do_not_leak_into_each_other(tiny, dflash, monkeypatch, pair):
    lm, _ = tiny
    _drive(lm, dflash, [PROMPTS[0], PROMPTS[1]], {0: pair[0], 1: pair[1]}, monkeypatch)


def test_zero_acceptance_every_round_decodes_like_plain(tiny, dflash, monkeypatch):
    """(d) every draft rejected every round: the stream is the plain one and the next token after each rejection is plain's."""
    lm, _ = tiny
    for ids in PROMPTS:
        _drive(lm, dflash, [ids], {0: 0}, monkeypatch)


def test_a_commit_that_keeps_the_rejected_tail_is_caught(tiny, dflash, monkeypatch):
    """Mutation control: a transaction that retains the whole window instead of the accepted prefix must fail the checks."""
    from mlx_vlm.speculative.cache_state import SpeculativeCacheTransaction

    original = SpeculativeCacheTransaction.commit

    def keep_everything(self, lengths):
        return original(
            self, [self.length] * len(lengths if not isinstance(lengths, int) else [0])
        )

    monkeypatch.setattr(SpeculativeCacheTransaction, "commit", keep_everything)
    lm, _ = tiny
    with pytest.raises(AssertionError):
        _drive(lm, dflash, [PROMPTS[0]], {0: 1}, monkeypatch)
