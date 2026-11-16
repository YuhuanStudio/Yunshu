"""One-dispatch tree plan (dflash_plan.plan_tree) equals search_tree + reorder + FastShape bit for bit."""

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.arch.qwen35 import dflash_plan, dflash_tree  # noqa: E402


def _lattice(seed, d=15, k=16, r=12):
    rng = np.random.default_rng(seed)
    return dflash_tree.GpuLattice(
        mx.array(rng.permutation(60000)[: d * k].reshape(d, k).astype(np.uint32)),
        mx.array(rng.normal(size=(d, k)).astype(np.float32) * 3),
        mx.array(rng.normal(size=(d, r)).astype(np.float32)),
        mx.array(rng.normal(size=(d, k, r)).astype(np.float32)),
        mx.array(rng.normal(size=(d, k, r)).astype(np.float32)),
        mx.array(rng.normal(size=(r,)).astype(np.float32)),
    )


def _same(a, b):
    assert a.shape == b.shape and a.dtype == b.dtype
    assert np.array_equal(np.array(a), np.array(b))


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("nodes", [1, 2, 7, 15, 24])
def test_plan_tree_equals_the_separate_dispatches(seed, nodes):
    lat = _lattice(seed)
    toks, parents = dflash_plan.search_tree(lat, nodes)
    toks, parents, ranks = dflash_plan.reorder(toks, parents)
    shape = dflash_plan.FastShape(parents, 15, original_ranks=ranks)
    want = (
        toks,
        parents,
        ranks,
        shape.depth_array(),
        shape.path_table(),
        shape.conv_index(),
        *shape.state_slots(),
    )
    ptoks, pparents, pranks, pshape = dflash_plan.plan_tree(lat, nodes, 15)
    got = (
        ptoks,
        pparents,
        pranks,
        pshape.depth_array(),
        pshape.path_table(),
        pshape.conv_index(),
        *pshape.state_slots(),
    )
    for a, b in zip(got, want, strict=True):
        _same(a, b)
    assert pshape.width == shape.width and pshape.max_depth == shape.max_depth
    _same(pshape.parents_array(), shape.parents_array())
    _same(pshape.original_ranks, shape.original_ranks)
