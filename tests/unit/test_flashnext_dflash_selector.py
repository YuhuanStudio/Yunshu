"""A greedy Flash-Next DFlash row drafts through the trained candidate selector, the way the drafter's own select walks it."""

from types import SimpleNamespace

import mlx.core as mx
import mlx.nn as nn
import pytest

from tests.support.harness_path import use_harness

use_harness()

from yunshu_engine.arch.qwen4 import flashnext_dflash as fd  # noqa: E402


class Selector(nn.Module):
    def __init__(self, vocab, hidden, rank, top_k):
        super().__init__()
        self.top_k = top_k
        self.predecessor_codebook = nn.Embedding(vocab, rank)
        self.successor_codebook = nn.Embedding(vocab, rank)
        self.hidden_projection = nn.Linear(hidden, rank, bias=False)


def _drafter(vocab=64, hidden=16, rank=8, top_k=5, seed=0):
    mx.random.seed(seed)
    sel = Selector(vocab, hidden, rank, top_k)
    head = nn.Linear(hidden, vocab, bias=False)
    mx.eval(sel.parameters(), head.parameters())
    return SimpleNamespace(
        candidate_selector=sel,
        config=SimpleNamespace(final_logit_softcapping=None),
        _logits=lambda h: head(h),
    )


def _upstream_select(draft, dh, anchor):
    """The upstream CandidateSelector.select loop, argmax sampler."""
    sel = draft.candidate_selector
    logits = draft._logits(dh)
    cands = mx.argpartition(logits, -sel.top_k, axis=-1)[..., -sel.top_k :]
    unary = mx.take_along_axis(logits, cands, axis=-1)
    hidden = sel.hidden_projection(dh)
    prev = anchor.reshape(-1)
    path = []
    for pos in range(hidden.shape[1]):
        edges = mx.sum(
            sel.predecessor_codebook(prev)[:, None]
            * hidden[:, pos, None]
            * sel.successor_codebook(cands[:, pos]),
            axis=-1,
        )
        j = mx.argmax(unary[:, pos] + edges, axis=-1).reshape(-1)
        prev = mx.take_along_axis(cands[:, pos], j[:, None], axis=-1)[:, 0]
        path.append(prev)
    return mx.stack(path, axis=1)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_the_chain_equals_the_drafters_own_selector_walk(seed):
    draft = _drafter(seed=seed)
    mx.random.seed(100 + seed)
    dh = mx.random.normal((1, 7, 16))
    anchor = mx.array([int(seed) + 3], dtype=mx.int32)
    got, sure = fd.selector_chain(draft, dh, anchor)
    want = _upstream_select(draft, dh, anchor).reshape(-1)
    mx.eval(got, sure, want)
    assert got.dtype == mx.int32 and got.shape == (7,)
    assert sure.shape == (7,)
    assert got.tolist() == want.tolist()


def test_the_edge_term_changes_the_chain_from_the_plain_argmax():
    draft = _drafter(seed=5)
    mx.random.seed(9)
    dh = mx.random.normal((1, 7, 16)) * 3
    chain, _ = fd.selector_chain(draft, dh, mx.array([4], dtype=mx.int32))
    plain = mx.argmax(draft._logits(dh)[0], axis=-1)
    mx.eval(chain, plain)
    assert chain.tolist() != plain.tolist()
