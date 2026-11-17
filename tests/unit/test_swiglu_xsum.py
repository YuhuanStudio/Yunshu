"""SwiGLU + group sums in one launch (kernels.swiglu_xsum) is bit-identical to the two-launch path."""

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

from yunshu_engine.blocks.linear import LaneLinear  # noqa: E402
from yunshu_engine.blocks import linear as lane_linear  # noqa: E402
from yunshu_engine.kernels import swiglu_xsum  # noqa: E402
from yunshu_engine.kernels.tensorfold import lane_qmm  # noqa: E402

pytestmark = pytest.mark.skipif(
    not lane_qmm.ready(),
    reason="lane tensor-op arithmetic self-test failed on this GPU / Metal compiler",
)


@pytest.fixture(autouse=True)
def _lane_everywhere(monkeypatch):
    monkeypatch.setattr(lane_linear, "STOCK_ROWS", 0)
    monkeypatch.setattr(lane_qmm, "_xs_cache", {})


def _xsum_reference(act, rows):
    k = int(act.shape[-1])
    mp = 16 * ((rows + 15) // 16)
    return lane_qmm._kernel("xsum")(
        inputs=[act, lane_qmm._mdims(rows, mp)],
        template=[("K", k), ("GS", 64)],
        grid=(k // 64, mp, 1),
        threadgroup=(min(k // 64, 256), 1, 1),
        output_shapes=[(k // 64, mp)],
        output_dtypes=[mx.float32],
    )[0]


def test_arithmetic_probe_found():
    assert swiglu_xsum.available()


@pytest.mark.parametrize(
    "rows,k", [(1, 128), (16, 17408), (17, 5120), (33, 640), (128, 512)]
)
def test_activation_and_sums_match_separate_launches(rows, k):
    from mlx_vlm.models.activations import swiglu

    mx.random.seed(rows + k)
    gate = (mx.random.normal((rows, k)) * 6).astype(mx.bfloat16)
    up = (mx.random.normal((rows, k)) * 3).astype(mx.bfloat16)
    act, xs = swiglu_xsum.swiglu_xsum(gate, up)
    ref = swiglu(gate, up)
    assert mx.array_equal(act.view(mx.uint16), ref.view(mx.uint16)).item()
    want = _xsum_reference(ref, rows)
    assert xs.shape == want.shape
    assert mx.array_equal(xs.view(mx.uint32), want.view(mx.uint32)).item()


@pytest.mark.parametrize("rows", [1, 16, 17, 40])
def test_down_projection_is_bit_identical(rows):
    from mlx_vlm.models.activations import swiglu

    mx.random.seed(7)
    k, n = 1024, 512
    lin = nn.Linear(k, n, bias=False)
    lin.set_dtype(mx.bfloat16)
    down = LaneLinear.from_quantized(
        nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4)
    )
    gate = (mx.random.normal((1, rows, k)) * 4).astype(mx.bfloat16)
    up = (mx.random.normal((1, rows, k)) * 2).astype(mx.bfloat16)
    expected = down(swiglu(gate, up))
    act2, xs = swiglu_xsum.swiglu_xsum(gate.reshape(rows, k), up.reshape(rows, k))
    act = act2.reshape(gate.shape)
    swiglu_xsum.register(act, xs)
    hit = lane_qmm._xs_cache[id(act)]
    assert hit[0] is act
    got = down._rows(act2, cache_input=act).reshape(1, rows, n)
    assert mx.array_equal(got.view(mx.uint16), expected.view(mx.uint16)).item()


def test_declines_unsupported_shapes():
    g = mx.zeros((4, 100), dtype=mx.bfloat16)
    assert swiglu_xsum.swiglu_xsum(g, g) is None  # K not a multiple of 64
    g = mx.zeros((200, 128), dtype=mx.bfloat16)
    assert swiglu_xsum.swiglu_xsum(g, g) is None  # beyond the lane row limit
    g = mx.zeros((4, 128), dtype=mx.float16)
    assert swiglu_xsum.swiglu_xsum(g, g) is None
