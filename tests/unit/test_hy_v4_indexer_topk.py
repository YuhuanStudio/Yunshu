"""The hy_v4 sparse-attention indexer's top-k must pick the k best positions at every cache length.

mlx-vlm compiles the selection with ``shapeless=True`` and an ``argpartition`` whose ``kth`` is negative: the compiled graph keeps the
``kth`` of the length it was first traced at, so any other length partitions at the wrong position and the "top-k" is not the top k (and
which wrong set it is depends on the first length the process ever saw: the engine's load probe sees a different one than a plain
``generate``). ``install_indexer_topk`` replaces it with the uncompiled selection."""

from __future__ import annotations

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
indexer = pytest.importorskip("mlx_vlm.models.hy_v4.indexer")


@pytest.fixture(autouse=True)
def _cpu():
    """The CPU argpartition (std::nth_element) leaves the tail unordered, which is what exposes a stale partition position; the GPU one
    orders its tail, so a stale position often still returns the right set there."""
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(before)


def _scores(n: int, seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    q = mx.array(rng.standard_normal((1, 2, 1, 8)).astype("float32"))
    k = mx.array(rng.standard_normal((1, 1, n, 8)).astype("float32"))
    w = mx.array(rng.random((1, 1, 2)).astype("float32") + 0.1)
    return q, k, w


def _expected(q, k, w, top_k: int) -> set[int]:
    s = (
        np.maximum(np.asarray(q @ k.swapaxes(-1, -2)), 0)
        * np.asarray(w.swapaxes(-1, -2))[..., None]
    )
    return set(np.argsort(-s.sum(axis=1).reshape(-1))[:top_k].tolist())


def test_upstream_is_still_wrong():
    """When this fails mlx-vlm fixed its indexer: delete ``upstream_fixes.install_indexer_topk`` and its vendor.json entry.

    Reproduced with tests/support/zeroadapt_repro_topk.py: first traced at length 52, the compiled selection is wrong at the later lengths."""
    stock = indexer._partition_scores
    if getattr(stock, "yunshu_fix", False):
        pytest.skip("the fix is already installed in this process")
    stock.cache_clear()
    rng = np.random.default_rng(0)
    wrong = 0
    for n in (52, 53, 54, 55, 56, 57, 90, 200):
        for _ in range(30):
            q, k, w = _scores(n, int(rng.integers(1 << 30)))
            got = np.asarray(stock(2, False)(q, k, w, None))[..., -2:]
            wrong += set(got.reshape(-1).tolist()) != _expected(q, k, w, 2)
    assert wrong, "the stock compiled selection is correct at every length"


def test_top_k_is_the_top_k_at_every_length_after_the_first():
    """The engine's decode thread traced the graph at a shorter length first (52, then 56 decoded wrong: the layer diff on the hy_v4 tiny
    showed the compiled selection returning the rank 2 and 3 positions for the top 2 while the plain one was right)."""
    from yunshu_engine import upstream_fixes

    upstream_fixes.install_indexer_topk()
    top_k = 2
    for n in (52, 56, 57, 90, 200, 53):
        q, k, w = _scores(n, n)
        chosen = np.asarray(indexer._partition_scores(top_k, False)(q, k, w, None))[
            ..., -top_k:
        ]
        assert set(chosen.reshape(-1).tolist()) == _expected(q, k, w, top_k), (
            f"length {n}"
        )


def test_masked_positions_are_never_chosen():
    from yunshu_engine import upstream_fixes

    upstream_fixes.install_indexer_topk()
    q, k, w = _scores(30, 5)
    mask = mx.array(np.arange(30) < 10).reshape(1, 1, 1, 30)
    chosen = np.asarray(indexer._partition_scores(3, True)(q, k, w, mask))[..., -3:]
    assert (chosen < 10).all()


def test_the_fix_is_installed_by_the_loader_hook():
    from yunshu_engine import upstream_fixes

    assert upstream_fixes.install_for("llama") == []
    upstream_fixes._installed.discard("hy_v4.indexer")
    assert upstream_fixes.install_for("hy_v4") == ["hy_v4.indexer"]
    assert getattr(indexer._partition_scores, "yunshu_fix", False)
