"""T0 proof of the lane layout's address arithmetic: the expressions the fused kernels' lane readers use."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("mlx.core")
import mlx.core as mx  # noqa: E402

from yunshu_engine.kernels.tensorfold import lane_qmm  # noqa: E402


def _case(n: int, k: int, bits: int):
    rng = np.random.default_rng(5)
    kw = k * bits // 32
    raw = rng.integers(0, 2**32, size=(n, kw), dtype=np.uint32)
    scales = rng.standard_normal((n, k // 64)).astype("float32")
    biases = rng.standard_normal((n, k // 64)).astype("float32")
    tiled = np.array(
        lane_qmm.tile_weight(mx.array(raw), lane_qmm.NT, 64, bits=bits)
    ).reshape(-1)
    sbt = np.array(
        lane_qmm.pack_scales(mx.array(scales), mx.array(biases)).astype(mx.float32)
    ).reshape(-1)
    return raw, scales, biases, tiled, sbt


@pytest.mark.parametrize("bits", [2, 3, 4, 5, 6, 8])
@pytest.mark.parametrize("n,k", [(32, 128), (64, 256), (96, 640)])
def test_every_chunk_of_every_row_is_found_at_its_lane_index(
    n: int, k: int, bits: int
) -> None:
    raw, scales, biases, tiled, sbt = _case(n, k, bits)
    kg64 = k // 64
    for o in range(n):
        for g32 in range(k // 32):
            at = lane_qmm.lane_word_index(o, g32, kg64, bits)
            assert np.array_equal(
                tiled[at : at + bits], raw[o, g32 * bits : (g32 + 1) * bits]
            )
            si = lane_qmm.lane_scale_index(o, g32, n)
            bf = np.float32(scales[o, g32 // 2]).astype(
                "float16"
            )  # sbt is bfloat16: compare in that precision
            assert sbt[si] == pytest.approx(
                float(
                    mx.array(scales[o, g32 // 2]).astype(mx.bfloat16).astype(mx.float32)
                )
            )
            assert sbt[si + 1] == pytest.approx(
                float(
                    mx.array(biases[o, g32 // 2]).astype(mx.bfloat16).astype(mx.float32)
                )
            )
            del bf


def test_a_wrong_chunk_half_or_tile_is_not_the_lane_index() -> None:
    raw, _, _, tiled, _ = _case(64, 256, 8)
    kg64 = 256 // 64
    o, g32 = 37, 5
    good = lane_qmm.lane_word_index(o, g32, kg64, 8)
    assert np.array_equal(tiled[good : good + 8], raw[o, g32 * 8 : (g32 + 1) * 8])
    for bad in (
        lane_qmm.lane_word_index(o, g32 ^ 1, kg64, 8),  # the other half of the 64-group
        lane_qmm.lane_word_index(o ^ 32, g32, kg64, 8),  # the other tile
    ):
        assert not np.array_equal(tiled[bad : bad + 8], raw[o, g32 * 8 : (g32 + 1) * 8])
