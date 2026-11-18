"""``top_logprobs_rows`` is the host view of ``top_logprobs_device`` (H-1b): one selection algorithm, not two.

``_old_rows`` is the previous implementation frozen verbatim as the oracle (a batched ``argpartition`` with a host-side tie sort, the
ambiguous rows redone on the device). The grid covers random rows, ties inside and across the k boundary, ``-inf`` tails, a fully masked
row, NaN rows, k from 0 past the vocabulary, one row and many, float32 and bfloat16. Ids must be equal; values bit-equal (NaN equals NaN).
"""

from __future__ import annotations

import math
from typing import cast

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.blocks.head import top_logprobs_device, top_logprobs_rows  # noqa: E402


def _old_rows(log_probs, k):
    n, vocab = log_probs.shape
    k = max(0, min(int(k), vocab))
    if k == 0 or n == 0:
        return [[] for _ in range(n)], [[] for _ in range(n)]
    idx = mx.argpartition(-log_probs, k - 1, axis=-1)[:, :k]
    vals = mx.take_along_axis(log_probs, idx, axis=-1)
    ambiguous = mx.logical_or(
        mx.sum(log_probs >= mx.min(vals, axis=-1, keepdims=True), axis=-1) != k,
        mx.any(mx.isnan(log_probs), axis=-1),
    )
    mx.eval(idx, vals, ambiguous)
    amb = cast(list, ambiguous.tolist())
    ids = cast(list[list[int]], idx.tolist())
    vs = cast(list[list[float]], vals.tolist())
    if any(amb):
        rows = [i for i, a in enumerate(amb) if a]
        sub = log_probs[mx.array(rows)]
        full, full_v = top_logprobs_device(sub, k)
        mx.eval(full, full_v)
        for r, fi, fv in zip(
            rows,
            cast(list[list[int]], full.tolist()),
            cast(list[list[float]], full_v.tolist()),
            strict=True,
        ):
            ids[r], vs[r] = fi, fv
            amb[r] = None
    out_i: list[list[int]] = []
    out_v: list[list[float]] = []
    for r in range(n):
        if amb[r] is None:
            out_i.append(ids[r])
            out_v.append(vs[r])
            continue
        order = sorted(range(k), key=lambda j: (-vs[r][j], ids[r][j]))
        out_i.append([ids[r][j] for j in order])
        out_v.append([vs[r][j] for j in order])
    return out_i, out_v


def _same(a, b):
    assert a[0] == b[0], "ids differ"
    for ra, rb in zip(a[1], b[1], strict=True):
        assert len(ra) == len(rb)
        for x, y in zip(ra, rb, strict=True):
            assert (math.isnan(x) and math.isnan(y)) or x == y


def _matrix(seed, rows, vocab):
    mx.random.seed(seed)
    base = mx.random.normal((rows, vocab)) * 3
    lp = (base - mx.logsumexp(base, axis=-1, keepdims=True)).tolist()
    if rows > 0:
        for j in (3, 40, 90, 91, 92):  # a tie at the top and across a k boundary
            lp[0][j % vocab] = 1.5 if j < 91 else 0.25
    if rows > 1:
        for j in range(0, vocab // 2):
            lp[1][j] = float("-inf")  # a constrained tail
    if rows > 2:
        lp[2] = [float("-inf")] * vocab
        lp[2][7 % vocab] = 0.0  # one token left
    if rows > 3:
        lp[3] = [float("-inf")] * vocab  # fully masked
    if rows > 4:
        lp[4][5 % vocab] = float("nan")
    if rows > 5:
        lp[5][11 % vocab] = lp[5][12 % vocab] = -0.0
        lp[5][13 % vocab] = 0.0
    return mx.array(lp)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("k", [0, 1, 2, 5, 20, 100, 400, 1000])
@pytest.mark.parametrize("rows,vocab", [(1, 64), (6, 300), (6, 2048), (3, 17)])
def test_the_rows_view_equals_the_frozen_old_implementation(rows, vocab, k, dtype):
    lp = _matrix(rows * 31 + vocab, rows, vocab).astype(dtype)
    _same(top_logprobs_rows(lp, k), _old_rows(lp, k))


def test_no_rows_and_k_zero_are_empty_lists():
    assert top_logprobs_rows(mx.zeros((0, 8)), 3) == ([], [])
    assert top_logprobs_rows(mx.zeros((2, 8)), 0) == ([[], []], [[], []])


def test_the_rows_view_is_the_device_selection_in_host_lists():
    lp = _matrix(5, 6, 300)
    ids, vals = top_logprobs_device(lp, 7)
    mx.eval(ids, vals)
    _same(top_logprobs_rows(lp, 7), (ids.tolist(), vals.tolist()))
