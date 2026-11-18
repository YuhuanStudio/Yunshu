"""One per-row log-softmax (H-1c): ``blocks.head.row_logprobs`` and the ``constrained_spec.normalize_rows`` adapter equal the two old copies.

A verify window of n rows and n plain steps must report the same bits, so each row is reduced on its own ``[1, V]`` block (never as one
``[n, V]`` block). ``_old_row_logprobs`` (round_driver/driver.py) and ``_old_normalize_rows`` (constrained_spec.py) are frozen verbatim
as the oracles; the grid covers 1, 2, 7 and 33 rows, vocab sizes that are and are not powers of two, float32 / bfloat16 / float16 and a
masked (-inf) row. Equality is bit for bit.
"""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

import numpy as np  # noqa: E402

from yunshu_engine.constrained_spec import normalize_rows  # noqa: E402


def _old_row_logprobs(x):
    n = int(x.shape[0])
    if n == 1:
        return x - mx.logsumexp(x, axis=-1, keepdims=True)
    return mx.concatenate(
        [
            x[j : j + 1] - mx.logsumexp(x[j : j + 1], axis=-1, keepdims=True)
            for j in range(n)
        ],
        axis=0,
    )


def _old_normalize_rows(logits):
    return mx.concatenate(
        [row - mx.logsumexp(row, axis=-1, keepdims=True) for row in logits[0, :, None]],
        axis=0,
    )


def _logits(rows, vocab, dtype, seed):
    mx.random.seed(seed)
    return (mx.random.normal((rows, vocab)) * 4).astype(dtype)


def _bits(a):
    return np.array(a.astype(mx.float32)).view(np.uint32)


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16, mx.float16])
@pytest.mark.parametrize("rows", [1, 2, 7, 33])
@pytest.mark.parametrize("vocab", [64, 1000, 2048, 5003])
def test_the_head_function_equals_the_old_driver_function_bit_for_bit(
    rows, vocab, dtype
):
    from yunshu_engine.blocks.head import row_logprobs

    x = _logits(rows, vocab, dtype, rows * 7 + vocab)
    got, want = row_logprobs(x), _old_row_logprobs(x)
    mx.eval(got, want)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.array_equal(_bits(got), _bits(want))


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("rows", [1, 3, 9])
def test_normalize_rows_equals_its_old_self_and_the_head_function(rows, dtype):
    from yunshu_engine.blocks.head import row_logprobs

    logits = _logits(rows, 700, dtype, rows)[None]
    got, want = normalize_rows(logits), _old_normalize_rows(logits)
    mx.eval(got, want)
    assert np.array_equal(_bits(got), _bits(want))
    assert np.array_equal(_bits(got), _bits(row_logprobs(logits[0])))


def test_a_masked_row_keeps_minus_infinity_and_a_window_row_equals_its_plain_step():
    from yunshu_engine.blocks.head import row_logprobs

    x = _logits(5, 300, mx.bfloat16, 3)
    tail = mx.arange(300)[None] >= 20  # row 2 keeps 20 tokens, the rest are masked
    x = mx.concatenate(
        [x[:2], mx.where(tail, mx.array(-float("inf"), x.dtype), x[2:3]), x[3:]], axis=0
    )
    window = row_logprobs(x)
    mx.eval(window)
    assert bool(mx.all(window[2, 20:] == -float("inf")))
    for j in range(
        5
    ):  # a window row reduced beside others == the same row reduced alone
        assert np.array_equal(
            _bits(window[j : j + 1]), _bits(row_logprobs(x[j : j + 1]))
        )
