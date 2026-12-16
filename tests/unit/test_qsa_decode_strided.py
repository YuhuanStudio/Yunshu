"""Strided QSA decode / verify attention is bit-identical to upstream's kernel on cache-style slice views."""

import mlx.core as mx
import numpy as np
import pytest
from mlx_vlm.models.qwen4_exp import qsa_kernel

from yunshu_engine.arch.qwen4.kernels import qsa_decode_strided as qds

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs a Metal GPU")

H, KV, D, TOPK, BLOCK = 24, 2, 256, 512, 4


def make(rows, keys, seed):
    rng = np.random.default_rng(seed)
    cap = keys + 100  # the cache hands out a slice of a larger buffer
    q = mx.array(rng.normal(size=(1, H, rows, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    k = mx.array(rng.normal(size=(1, KV, cap, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    v = mx.array(rng.normal(size=(1, KV, cap, D)).astype(np.float32)).astype(
        mx.bfloat16
    )
    ends = np.arange(keys - rows + 1, keys + 1, dtype=np.int32)
    blocks = np.full((1, rows, TOPK), -1, dtype=np.int32)
    for i, end in enumerate(ends):
        pick = rng.permutation(int(end) // BLOCK)[:TOPK]
        blocks[0, i, : len(pick)] = pick
    return (
        q,
        k[:, :, :keys, :],
        v[:, :, :keys, :],
        mx.array(blocks),
        mx.array(ends[None]),
    )


@pytest.mark.parametrize("rows,keys", [(1, 2600), (2, 4099), (2, 33000), (5, 3000)])
def test_bit_identical_to_upstream(rows, keys):
    q, k, v, blocks, ends = make(rows, keys, rows + keys)
    scale = D**-0.5
    want = qsa_kernel.qsa_sparse_attention(
        q, k, v, blocks, ends, scale=scale, block_size=BLOCK, allow_sparse_decode=True
    )
    got = qds.attend(q, k, v, blocks, ends, scale=scale, block_size=BLOCK)
    mx.eval(want, got)
    assert mx.array_equal(want, got).item()


def test_install_replaces_the_module_function_once():
    qds.install()
    qds.install()
    try:
        assert qsa_kernel.qsa_sparse_attention._yunshu_strided
        import inspect

        assert (
            tuple(inspect.signature(qsa_kernel.qsa_sparse_attention).parameters)
            == qds.EXPECTED_PARAMETERS
        )
    finally:
        # The patch lives only for this test: worker processes run other files' tests
        # afterwards and they must see upstream (the threadgroup-cap gate tests assert
        # a clean slate).
        qds.uninstall()


@pytest.mark.parametrize(
    "rows,keys,tail", [(1, 4100, 1), (2, 4099, 7), (2, 6000, 1024), (1, 3000, 3)]
)
def test_segmented_kernel_bit_identical_to_one_buffer(rows, keys, tail):
    from yunshu_engine.arch.qwen4.kernels.qsa_index_capacity import SegmentedKV

    q, k, v, blocks, ends = make(rows, keys, rows + keys + tail)
    scale = D**-0.5
    want = qds.attend(q, k, v, blocks, ends, scale=scale, block_size=BLOCK)
    split = keys - tail  # a block of BLOCK tokens may straddle the split
    # prefix and tail live in different buffers with their own capacity
    kp = mx.contiguous(k[:, :, :split, :])
    vp = mx.contiguous(v[:, :, :split, :])
    kt = mx.zeros((1, KV, tail + 50, D), dtype=k.dtype)
    vt = mx.zeros((1, KV, tail + 50, D), dtype=k.dtype)
    kt[:, :, :tail, :] = k[:, :, split:, :]
    vt[:, :, :tail, :] = v[:, :, split:, :]
    got = qds.attend_segments(
        q,
        SegmentedKV(kp, kt[:, :, :tail, :]),
        SegmentedKV(vp, vt[:, :, :tail, :]),
        blocks,
        ends,
        scale=scale,
        block_size=BLOCK,
    )
    mx.eval(want, got)
    assert mx.array_equal(want, got).item()
