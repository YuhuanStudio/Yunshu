"""Draft scores see the accepted tokens still waiting for the host commit."""

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
from yunshu_engine.arch.qwen35 import dflash_tree as dt  # noqa: E402
from yunshu_engine.text_logit_processors import GeneratedTokenPenalty  # noqa: E402


def _drafter():
    sel = SimpleNamespace(
        top_k=2,
        hidden_projection=lambda h: mx.zeros((1, 2, 1)),
        successor_codebook=lambda ids: mx.zeros((*ids.shape, 1)),
        predecessor_codebook=lambda ids: mx.zeros((*ids.shape, 1)),
    )
    return SimpleNamespace(
        candidate_selector=sel,
        config=SimpleNamespace(final_logit_softcapping=None),
        _logits=lambda h: mx.array([[[10.0, 9.0, 8.0, 7.0]] * 2]),
    )


def test_draft_penalty_includes_bonus_even_on_first_greedy_round():
    penalty = GeneratedTokenPenalty(1.0, 5.0)
    d = _drafter()
    lat = dt.lattice_from_hidden(d, mx.zeros((1, 2, 1)), mx.array([0]), penalty=penalty)
    assert all(0 not in row for row in lat.cands.tolist())
    assert penalty._cnt is None  # a proposal never commits anything


def test_prebuilt_proposal_counts_only_accepted_path_without_mutating_penalty():
    penalty = GeneratedTokenPenalty(1.0, 5.0)
    penalty.process_last_token(3, mx.zeros((1, 4)))
    before = np.array(penalty._cnt)
    d = _drafter()
    # Accepted root + draft: [0, 1]; the padded 2s must not be counted.
    lat = dt.lattice_from_hidden(
        d,
        mx.zeros((1, 2, 1)),
        mx.array([3]),
        penalty=penalty,
        uncommitted=(mx.array([0, 1, 2, 2]), mx.array([2])),
    )
    assert all(2 in row for row in lat.cands.tolist())
    for ids, scores in zip(lat.cands.tolist(), lat.unary.tolist(), strict=True):
        assert dict(zip(ids, scores, strict=True))[2] == 8.0
    np.testing.assert_array_equal(np.array(penalty._cnt), before)


@pytest.mark.parametrize("sampled", [False, True])
def test_changed_proposals_emit_the_serial_target_tokens_on_cpu(sampled):
    from yunshu_engine.arch.qwen35.tree_verify import TreeShape
    from yunshu_engine.batch_runner import RowParams
    from yunshu_engine.constrained_spec import normalize_rows
    from yunshu_engine.keyed_sampling import KeyedSampler, tree_target_rows

    sampler = KeyedSampler(RowParams(0.7, 1.0, 0, 0.0), 481) if sampled else None
    raw = mx.array([[10.0, 9.0, 8.0, 7.0]])
    serial_penalty = GeneratedTokenPenalty(1.0, 5.0)
    serial, pending = [3], 3
    for pos in range(63):
        logits = serial_penalty.process_last_token(pending, raw)
        lp = normalize_rows(logits[None])
        pending = int(
            (
                sampler.sample_positions(lp, mx.array([pos]))
                if sampled
                else mx.argmax(lp, axis=-1)
            ).item()
        )
        serial.append(pending)

    counts = []
    for improved in (False, True):
        penalty = GeneratedTokenPenalty(1.0, 5.0)
        output, accepted = [3], 0
        while len(output) < 64:
            root = output[-1]
            lat = dt.lattice_from_hidden(
                _drafter(),
                mx.zeros((1, 2, 1)),
                mx.array([root]),
                penalty=penalty if improved else None,
                keyed=sampler,
                committed=len(output) - 1,
            )
            # A complete binary tree of depth two, from the actual lattice.
            ranked = [
                sorted(zip(ids, scores, strict=True), key=lambda x: -x[1])
                for ids, scores in zip(
                    lat.cands.tolist(), lat.unary.tolist(), strict=True
                )
            ]
            a, b = [x[0] for x in ranked[0]]
            c, d = [x[0] for x in ranked[1]]
            window = [root, a, b, c, d, c, d]
            shape = TreeShape([-1, 0, 0, 1, 1, 2, 2])
            target, _ = tree_target_rows(
                mx.broadcast_to(raw, (1, 7, 4)),
                shape,
                len(output) - 1,
                sampler,
                penalty=penalty,
                window=mx.array(window),
            )
            chosen = target.reshape(-1).tolist()
            path = dt.walk(window, shape.parents, chosen)
            fed = [window[i] for i in path]
            penalty.commit_tokens(fed)
            output.extend(fed[1:] + [chosen[path[-1]]])
            accepted += len(path) - 1
        assert output[:64] == serial
        counts.append(accepted)
    if not sampled:
        assert counts[1] != counts[0], counts


def test_prebuild_passes_the_gpu_accepted_path_to_proposal_counts(monkeypatch):
    from yunshu_engine.arch.qwen35 import dflash, dflash_plan, dflash_ring, tree_verify

    penalty = GeneratedTokenPenalty(1.0, 5.0)
    penalty.process_last_token(3, mx.zeros((1, 4)))
    before = np.array(penalty._cnt)
    row = SimpleNamespace(
        drafting=True,
        force=None,
        req=SimpleNamespace(guide=None, budget=None),
        keyed=None,
        penalty=penalty,
        generated=1,
    )
    lane = SimpleNamespace(
        can_draft=True,
        draft=_drafter(),
        tails={},
        prebuilt={},
        rings={id(row): SimpleNamespace(append=lambda *args: None)},
    )
    monkeypatch.setattr(
        dflash_plan,
        "walk_gpu",
        lambda *args: (
            mx.array([0, 2, 2, 2]),
            mx.array([2]),
            mx.array([3]),
        ),
    )
    monkeypatch.setattr(dflash_ring, "draft_hidden", lambda *args: mx.zeros((1, 2, 1)))
    monkeypatch.setattr(tree_verify, "prepare_tree_commit", lambda *args: {})
    window = SimpleNamespace(
        tokens=mx.array([0, 2, 1, 2]), shape=tree_verify.TreeShape([-1, 0, 0, 2])
    )
    res = SimpleNamespace(captured=[mx.zeros((1, 4, 1))])
    result = dflash.DFlashBatch._prebuild(
        lane,
        [row],
        [window],
        [res],
        [(mx.zeros((4,)), None, None)],
        [3],
        {},
    )
    assert result == {0: {}}
    assert all(2 in ids for ids in lane.prebuilt[id(row)].cands.tolist())
    np.testing.assert_array_equal(np.array(penalty._cnt), before)
