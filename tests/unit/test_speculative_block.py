"""The shared draft -> verify -> accept contract (blocks/speculative.py)."""

import pytest

from yunshu_engine.blocks.speculative import Drafter, Proposal, accepted_length
from yunshu_engine.round_driver.ngram import NgramDrafter


def test_pending_token_is_always_kept():
    assert accepted_length([7], [9]) == 1
    assert (
        accepted_length([7, 1, 2], [9, 3, 4]) == 1
    )  # first draft differs from the target's token


def test_longest_matching_prefix_is_kept():
    # window [pending, d1, d2, d3]; target[j] follows window[j]
    assert accepted_length([7, 1, 2, 3], [1, 2, 9, 5]) == 3  # d1, d2 land, d3 differs
    assert (
        accepted_length([7, 1, 2, 3], [1, 2, 3, 5]) == 4
    )  # all drafts land, the bonus token follows


def test_matches_the_loop_the_driver_used():
    import random

    rng = random.Random(0)
    for _ in range(200):
        n = rng.randint(1, 8)
        window = [rng.randint(0, 3) for _ in range(n)]
        target = [rng.randint(0, 3) for _ in range(n)]
        keep = 1
        while keep < len(window) and window[keep] == target[keep - 1]:
            keep += 1
        assert accepted_length(window, target) == keep


def test_proposal_is_a_chain_unless_it_names_parents():
    chain = Proposal((1, 2, 3))
    assert chain.parents is None and len(chain) == 3
    tree = Proposal((1, 2, 3), parents=(-1, -1, 0))
    assert tree.parents == (-1, -1, 0)


def test_the_generic_ngram_drafter_satisfies_the_protocol():
    assert isinstance(NgramDrafter(), Drafter)


def test_accept_chain_returns_the_driver_tokens():
    from yunshu_engine.blocks.speculative import accept

    # window [7, 1, 2, 3]; the target agrees with the first two drafts, then says 8
    got = accept(7, Proposal((1, 2, 3)), [1, 2, 8, 5])
    assert got.path == (0, 1, 2) and got.tokens == (1, 2, 8)
    # nothing lands: only the bonus token
    assert accept(7, Proposal((1, 2)), [9, 0, 0]).tokens == (9,)


def test_chain_and_tree_accept_agree_on_a_chain():
    import random

    from yunshu_engine.blocks.speculative import accept, accepted_path

    rng = random.Random(1)
    for _ in range(200):
        n = rng.randint(1, 7)
        draft = tuple(rng.randint(0, 2) for _ in range(n))
        target = [rng.randint(0, 2) for _ in range(n + 1)]
        chain = accept(5, Proposal(draft), target)
        parents = (-1, *range(n - 1)) if n else ()
        tree = accept(5, Proposal(draft, parents=parents), target)
        assert chain == tree
        window = [5, *draft]
        assert accepted_path(window, [-1, *range(n)], target) == list(chain.path)


def test_tree_accept_follows_the_matching_branch():
    from yunshu_engine.blocks.speculative import accept

    # draft nodes: 0:a(child of pending) 1:b(child of pending) 2:c(child of node 1)
    prop = Proposal((10, 11, 12), parents=(-1, -1, 1))
    got = accept(
        7, prop, [11, 0, 12, 99]
    )  # target after pending is 11 -> node 1; after it 12 -> node 2
    assert got.path == (0, 2, 3) and got.tokens == (11, 12, 99)


def test_generic_batch_is_a_window_transaction():
    from yunshu_engine.blocks.speculative import WindowTransaction
    from yunshu_engine.round_driver.generic import GenericBatch

    batch = object.__new__(GenericBatch)
    assert isinstance(batch, WindowTransaction)


def test_decode_batch_is_a_window_transaction():
    from yunshu_engine.arch.qwen35.decode_batch import DecodeBatch
    from yunshu_engine.blocks.speculative import WindowTransaction

    assert isinstance(object.__new__(DecodeBatch), WindowTransaction)


def test_flash_next_batch_is_a_window_transaction():
    from yunshu_engine.arch.qwen4.flashnext import FlashNextBatch
    from yunshu_engine.blocks.speculative import WindowTransaction

    assert isinstance(object.__new__(FlashNextBatch), WindowTransaction)


def test_window_spans_lay_the_rows_back_to_back():
    from yunshu_engine.blocks.speculative import window_spans

    assert window_spans([2, 1, 3]) == [(0, 2), (2, 3), (3, 6)]
    assert window_spans([]) == []


def test_check_rows_names_the_caller_and_the_defect():
    from yunshu_engine.blocks.speculative import check_rows

    shared = object()
    with pytest.raises(
        ValueError, match="demo needs matching nonempty tokens and caches"
    ):
        check_rows([], [], "demo")
    with pytest.raises(
        ValueError, match="demo needs matching nonempty tokens and caches"
    ):
        check_rows([1, 2], [shared], "demo")
    with pytest.raises(ValueError, match="demo needs independent caches"):
        check_rows([1, 2], [shared, shared], "demo")
    check_rows([1, 2], [object(), object()], "demo")
