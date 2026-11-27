"""engagement.cheap: an unlocked per-call counter for hot sites (lane_linear), reported by snapshot relative to reset."""

from yunshu_engine import engagement


def test_cheap_counter_in_snapshot_and_reset():
    engagement.reset()
    cell = engagement.cheap("test_cheap_site")
    assert engagement.cheap("test_cheap_site") is cell
    assert "test_cheap_site" not in engagement.snapshot()
    for _ in range(5):
        cell[0] += 1
    assert engagement.snapshot()["test_cheap_site"]["count"] == 5
    engagement.reset()
    assert "test_cheap_site" not in engagement.snapshot()
    cell[0] += 2
    assert engagement.snapshot()["test_cheap_site"]["count"] == 2


def test_lane_linear_rows_bump_the_counter():
    from yunshu_engine.blocks import linear

    assert linear._CALLS is engagement.cheap("lane_linear")


def test_lane_projection_call_bumps_lane_linear():
    import pytest

    mx = pytest.importorskip("mlx.core")
    nn = pytest.importorskip("mlx.nn")
    from yunshu_engine.blocks import linear as lane_linear
    from yunshu_engine.kernels.tensorfold.lane_qmm import ready

    if not ready():
        pytest.skip("lane matmul not certified on this GPU")
    lin = nn.Linear(256, 64, bias=False)
    lin.set_dtype(mx.bfloat16)
    lane = lane_linear.LaneLinear.from_quantized(nn.QuantizedLinear.from_linear(lin, group_size=64, bits=4))
    engagement.reset()
    mx.eval(lane(mx.zeros((3, 256), mx.bfloat16)))
    mx.eval(lane(mx.zeros((1, 256), mx.bfloat16)))
    assert engagement.snapshot()["lane_linear"]["count"] == 2


def test_pil_image_read_channels_last_bumps_pil_channels_last():
    import pytest

    np = pytest.importorskip("numpy")
    pytest.importorskip("PIL")
    from PIL import Image

    from yunshu_engine import image_processor_fixes as fixes

    patched = fixes.install()
    if not patched:
        pytest.skip("no image processor module in this mlx-vlm build")
    import importlib

    module = importlib.import_module(patched[0])
    try:
        engagement.reset()
        image = Image.new("RGB", (8, 1))
        arr = module.to_numpy_array(image)
        module.infer_channel_dimension_format(arr)
        assert engagement.snapshot()["pil_channels_last"]["count"] == 1
        module.infer_channel_dimension_format(np.zeros((3, 8, 8)))  # a plain array: not counted as PIL
        assert engagement.snapshot()["pil_channels_last"]["count"] == 1
    finally:
        fixes.uninstall()


def test_image_processor_fixes_install_reports_the_patched_modules_on_every_call():
    """install() is idempotent; a second call used to return [] (every module already patched), so the test above skipped
    'no image processor module' whenever another test of the same xdist worker had installed first (the intermittent
    skip 365 > budget 364 on the M3)."""
    from yunshu_engine import image_processor_fixes as fixes

    first = fixes.install()
    assert fixes.install() == first
