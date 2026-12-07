"""The hardware self-tests that replaced the untested-generation list pass on the device the tests run on (Metal only).

``lane_qmm.ready()`` (lane matmul rows == singleton, close to stock QMM) and ``ragged_attention.tile_ready()`` (tile attention nonzero, token-row
invariant) are certified once per device + OS + MLX by ``gpu_probe.certified``; a device where they fail would silently lose the lane kernels."""

import pytest

mx = pytest.importorskip("mlx.core")
pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def _virtual_gpu():
    from yunshu_engine.kernels import gpu_probe

    return gpu_probe.caps().paravirtual


@pytest.mark.skipif(
    _virtual_gpu(),
    reason="a VM's paravirtual Metal has no MetalPerformancePrimitives: the tensor-op self-tests cannot certify there",
)
def test_lane_matmul_and_tile_attention_certify_on_this_device(tmp_path, monkeypatch):
    monkeypatch.setenv(
        "HOME", str(tmp_path)
    )  # a fresh certificate store: the self-tests really run
    from yunshu_engine.kernels import gpu_probe, ragged_attention
    from yunshu_engine.kernels.tensorfold import lane_qmm

    gpu_probe.reset_caps_for_tests()
    saved = (
        lane_qmm._VARIANT,
        list(lane_qmm._READY),
        list(ragged_attention._TILE_READY),
    )
    lane_qmm._READY.clear()
    ragged_attention._TILE_READY.clear()
    try:
        assert lane_qmm.ready() is True
        assert ragged_attention.tile_ready() is True
        assert (tmp_path / ".yunshu" / "cache" / "device_certs.json").is_file()
        assert set(gpu_probe._CERTS.values()) == {True}
    finally:
        lane_qmm._READY[:] = saved[1]
        ragged_attention._TILE_READY[:] = saved[2]
        gpu_probe.reset_caps_for_tests()
