"""``_attend`` trusts host integers (row_lengths, max_length): a bad call raises and is counted instead of returning attention over the wrong keys.
The checks run before any kernel launch, so they hold on the CPU."""

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine import fallbacks
from yunshu_engine.kernels import ragged_attention as ra

D, HKV, CAP = 256, 1, 1024


def _call(
    *, rows=1, lengths=(900,), max_length=None, row_lengths=None, h=8, d=D, impl="auto"
):
    q = mx.zeros((rows, h, 1, d), dtype=mx.bfloat16)
    k = mx.zeros((rows, HKV, CAP, d), dtype=mx.bfloat16)
    return ra._attend(
        q,
        k,
        k,
        mx.array(list(lengths), dtype=mx.int32),
        1.0,
        max_length,
        None,
        None,
        impl,
        row_lengths,
    )


@pytest.fixture(autouse=True)
def _counters():
    fallbacks.reset()
    yield
    fallbacks.reset()


def test_a_max_length_below_a_row_length_is_refused_not_silently_truncated():
    with pytest.raises(ValueError, match="below a row length"):
        _call(lengths=(900,), max_length=600, row_lengths=(900,), impl="key_parallel")
    assert fallbacks.counts()["ragged_attention_bad_call"]["count"] == 1


def test_a_row_length_over_the_buffer_is_refused():
    with pytest.raises(ValueError, match="exceeds the buffer capacity"):
        _call(lengths=(2000,), row_lengths=(2000,), impl="key_parallel")


def test_the_row_length_count_must_match_the_query_rows():
    with pytest.raises(ValueError, match="row_lengths for"):
        _call(rows=1, lengths=(100,), row_lengths=(100, 100), impl="key_parallel")


def test_too_many_query_heads_per_kv_head_for_the_per_head_kernel_is_refused():
    with pytest.raises(ValueError, match="per-head"):
        # head_dim 64 -> per_head; G = 64
        _call(h=64, d=64, lengths=(100,), impl="auto")


def test_the_grouped_and_loop_callers_pass_consistent_host_lengths():
    # the T > 8 loop derives row_lengths and max_length together (n - off each): the bad pair is refused at the first group too
    q = mx.zeros((1, 8, 12, D), dtype=mx.bfloat16)
    k = mx.zeros((1, HKV, CAP, D), dtype=mx.bfloat16)
    with pytest.raises(ValueError):
        ra.ragged_decode_attention(
            q,
            k,
            k,
            mx.array([900], dtype=mx.int32),
            1.0,
            max_length=500,
            impl="tile",
            row_lengths=(900,),
        )
