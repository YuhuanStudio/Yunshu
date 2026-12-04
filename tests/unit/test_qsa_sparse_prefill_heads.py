"""CPU checks of the QSA prefill kernel's head-count generalisation (no GPU: ready() is stubbed)."""

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen4.kernels import qsa_sparse_prefill as qsp


@pytest.fixture
def m5(monkeypatch):
    monkeypatch.setattr(qsp, "ready", lambda: True)


def _args(heads, rows=8, keys=2048, kv=2):
    q = mx.zeros((1, heads, rows, qsp.D), dtype=mx.bfloat16)
    k = mx.zeros((1, kv, keys, qsp.D), dtype=mx.bfloat16)
    v = mx.zeros((1, kv, keys, qsp.D), dtype=mx.bfloat16)
    blocks = mx.zeros((1, rows, qsp.TOPK), dtype=mx.int32)
    return q, k, v, blocks, qsp.BLOCK


@pytest.mark.parametrize("heads", [16, 24])
def test_supported_head_counts_are_eligible(m5, heads):
    assert qsp.eligible(*_args(heads))


@pytest.mark.parametrize("heads", [20, 12, 32])
def test_other_head_counts_are_rejected_and_named(m5, heads):
    args = _args(heads)
    assert not qsp.eligible(*args)
    reason = qsp.ineligible_reason(*args)
    assert "queries [1,16/24,T>2,256]" in reason
    assert f"queries=(1, {heads}, 8, 256)" in reason


def test_other_eligibility_conditions_still_hold(m5):
    q, k, v, blocks, bs = _args(16)
    assert not qsp.eligible(q, k, v, blocks, bs + 1)  # block size
    assert not qsp.eligible(q, k, v, blocks[..., :256], bs)  # top-k
    assert not qsp.eligible(q, k[:, :1], v[:, :1], blocks, bs)  # key heads
    assert not qsp.eligible(q[:, :, :2], k, v, blocks[:, :2], bs)  # T must be > 2
    assert not qsp.eligible(q.astype(mx.float16), k, v, blocks, bs)  # dtype


@pytest.mark.parametrize("heads, gqa", [(16, 8), (24, 12)])
def test_generated_source_carries_the_head_constants(heads, gqa):
    src = qsp.kernel_source(heads)
    assert f"H = {heads}, GQA = {gqa}," in src
    assert "__HEADS__" not in src and "__GQA__" not in src


def test_sources_differ_only_in_the_head_constants():
    a, b = qsp.kernel_source(16), qsp.kernel_source(24)
    assert a.replace("H = 16, GQA = 8,", "H = 24, GQA = 12,") == b


def test_unsupported_head_count_has_no_kernel_source():
    with pytest.raises(ValueError):
        qsp.kernel_source(20)

