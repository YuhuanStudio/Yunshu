from yunshu_engine.kernels import lane_qmv as lq


def test_supports_the_lane_layout_only():
    assert lq.supports(8192, 2048, 4, 64, True)
    assert not lq.supports(8192, 2048, 8, 64, True)  # 4-bit only
    assert not lq.supports(8192, 2048, 4, 64, False)  # tiled layout only
    assert not lq.supports(8193, 2048, 4, 64, True)


def test_split_k_is_eight_slices_or_one_group_each():
    assert lq.split_k(8192, 2048) == 8
    assert lq.split_k(5120, 17408) == 8
    assert lq.split_k(512, 256) == 4  # K = 256: four groups
    assert lq.split_k(2048, 512) == 8


def test_matches_stock_quantized_matmul_on_the_lane_layout():
    """The vector kernel on the lane layout against MLX's quantized matmul on the same weights (needs a Metal GPU)."""
    import mlx.core as mx
    import pytest

    if not mx.metal.is_available():
        pytest.skip("no Metal GPU")
    from yunshu_engine.kernels.tensorfold import lane_qmm

    for n, k in ((512, 2048), (4096, 2048), (2048, 4096), (256, 512)):
        w = mx.random.normal((n, k), key=mx.random.key(n + k)).astype(mx.bfloat16)
        x = mx.random.normal((1, k), key=mx.random.key(k)).astype(mx.bfloat16)
        q, s, b = mx.quantize(w, group_size=64, bits=4)
        want = mx.quantized_matmul(
            x, q, s, b, transpose=True, group_size=64, bits=4
        ).astype(mx.float32)
        tiled = lane_qmm.tile_weight(q, lane_qmm.NT, 64, bits=4)
        sbt = lane_qmm.pack_scales(s, b)
        for sk in (1, 2, 4, lq.split_k(n, k)):
            got = lq.qmv_one(x, tiled, sbt, n, k, sk).astype(mx.float32)
            assert got.shape == (1, n)
            # both round the same float sums to bf16 (one ulp apart at worst: the summation order differs)
            tol = 0.02 * float(mx.max(mx.abs(want)).item()) + 1e-3
            assert float(mx.max(mx.abs(got - want)).item()) <= tol, (n, k, sk)
