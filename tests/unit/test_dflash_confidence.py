"""SPEC-42: the drafter's sureness caps a DFlash2 chain's verify width below the depth table's width."""

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen4.flashnext_dflash import (
    SURE_FLOOR,
    draft_chain,
    pack_draft,
    peak_share,
    sure_depth,
)


def test_the_floor_is_the_measured_one():
    assert SURE_FLOOR == 0.35


def test_sure_depth_takes_leading_positions_while_the_running_product_holds():
    # running products: 0.9, 0.72, 0.36, 0.036
    sure = [0.9, 0.8, 0.5, 0.1, 0.9]
    assert sure_depth(sure, 0.3, 7) == 3
    assert sure_depth(sure, 0.7, 7) == 2
    assert sure_depth(sure, 0.01, 7) == 5


def test_sure_depth_is_at_least_one_and_at_most_the_width():
    assert sure_depth([0.01, 0.9], 0.5, 7) == 1
    assert sure_depth([0.99] * 7, 0.1, 3) == 3
    assert sure_depth([], 0.5, 7) == 1


def test_peak_share_is_the_softmax_of_the_best_entry():
    with mx.stream(mx.cpu):
        got = peak_share(
            mx.array(
                [[0.0, 0.0, 0.0, 0.0], [10.0, 0.0, -50.0, -50.0], [1.0, 1.0, 1.0, 1.0]]
            )
        )
        values = [float(x) for x in got.tolist()]
    assert values[0] == pytest.approx(0.25)
    assert values[1] == pytest.approx(0.99995, abs=1e-4)
    assert values[2] == pytest.approx(0.25)


def test_a_packed_draft_keeps_token_ids_exact():
    with mx.stream(mx.cpu):
        ids = mx.array([248000, 151935, 7], dtype=mx.int32)
        packed = pack_draft(ids, mx.array([0.9, 0.5, 0.1]))
        assert packed.shape == (2, 3)
        assert draft_chain(packed).tolist() == [248000, 151935, 7]
        assert draft_chain(packed).dtype == mx.int32


def _fake_draft(seed: int, vocab=64, hidden=16, rank=8, positions=7, top_k=4):
    from types import SimpleNamespace

    mx.random.seed(seed)
    pred = mx.random.normal((vocab, rank))
    succ = mx.random.normal((vocab, rank))
    logits = mx.random.normal((1, positions, vocab)) * 2.0
    proj = mx.random.normal((hidden, rank))
    sel = SimpleNamespace(
        top_k=top_k,
        hidden_projection=lambda dh: dh @ proj,
        predecessor_codebook=lambda ids: pred[ids],
        successor_codebook=lambda ids: succ[ids],
    )
    draft = SimpleNamespace(
        candidate_selector=sel,
        config=SimpleNamespace(final_logit_softcapping=None),
        _draft_vocab=None,
        _logits=lambda dh: logits,
    )
    return draft, mx.random.normal((1, positions, hidden))


def _walked_one_position_at_a_time(draft, dh, anchor):
    """The walk the drafter's own ``select`` does: the codebook rows of the token picked before, a product-sum per position."""
    from yunshu_engine.arch.qwen35 import dflash_tree

    sel = draft.candidate_selector
    logits = draft._logits(dh)[0]
    cands = dflash_tree.top_k_ids(logits, sel.top_k)
    unary = mx.take_along_axis(logits, cands, axis=-1).astype(mx.float32)
    hproj = sel.hidden_projection(dh)[0].astype(mx.float32)
    prev, path, sure = anchor.reshape(-1), [], []
    for pos in range(int(cands.shape[0])):
        edges = mx.sum(
            sel.predecessor_codebook(prev).astype(mx.float32)
            * hproj[pos][None]
            * sel.successor_codebook(cands[pos]).astype(mx.float32),
            axis=-1,
        )
        scores = unary[pos] + edges
        prev = mx.take(cands[pos], mx.argmax(scores)).reshape(1)
        path.append(prev)
        sure.append(float(peak_share(scores[None])[0]))
    return [int(p[0]) for p in path], sure


@pytest.mark.parametrize("seed", range(6))
def test_the_batched_edge_walk_is_the_drafters_own_walk(seed):
    """SPEC-42: all pairwise edges in one batched matmul give the chain the per-position product-sum walk gives, with the same sureness."""
    from yunshu_engine.arch.qwen4.flashnext_dflash import selector_chain

    with mx.stream(mx.cpu):
        draft, dh = _fake_draft(seed)
        anchor = mx.array([seed + 3], dtype=mx.int32)
        chain, sure = selector_chain(draft, dh, anchor)
        want, want_sure = _walked_one_position_at_a_time(draft, dh, anchor)
        assert chain.tolist() == want
        assert [float(x) for x in sure.tolist()] == pytest.approx(want_sure, abs=1e-4)
        assert chain.dtype == mx.int32 and sure.shape == (7,)
