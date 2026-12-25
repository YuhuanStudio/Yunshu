"""Vision attention padded to 96 gives the scores of the unpadded call: the added columns are zero and the scale
stays that of the true head_dim."""

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from mlx_vlm.models.base import ensure_fused_sdpa

from yunshu_engine.kernels import gpu_probe, vision_head_pad

N = 640


def _qkv(width, dtype):
    mx.random.seed(width)
    return (mx.random.normal((1, 4, N, width)).astype(dtype) for _ in range(3))


def _window_mask(window=64):
    block = mx.arange(N) // window
    return (block[:, None] == block[None, :])[None, None]


def _distance(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return float((mx.linalg.norm(a - b) / mx.linalg.norm(b)).item())


@pytest.mark.parametrize("width", [64, 72, 80, 96, 128])
@pytest.mark.parametrize("masked", [False, True])
def test_padded_scores_are_the_unpadded_ones(width, masked):
    q, k, v = _qkv(width, mx.bfloat16)
    scale = width**-0.5
    mask = _window_mask() if masked else None
    reference = mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32),
        k.astype(mx.float32),
        v.astype(mx.float32),
        scale=scale,
        mask=mask,
    )
    upstream = ensure_fused_sdpa(q, k, v, scale, mask=mask)
    ours = vision_head_pad._padded(ensure_fused_sdpa)(q, k, v, scale, mask=mask)
    assert ours.shape == upstream.shape and ours.dtype == upstream.dtype
    assert _distance(ours, reference) <= _distance(upstream, reference) * 1.05 + 1e-4


def test_a_window_shorter_than_mlx_pads_is_upstreams_call():
    calls = []

    def upstream(q, k, v, scale, mask=None):
        calls.append(q.shape)
        return q

    q = mx.zeros((1, 4, 64, 72), dtype=mx.bfloat16)
    vision_head_pad._padded(upstream)(q, q, q, 1.0)
    assert calls == [q.shape]


def test_install_rebinds_the_vision_modules_and_uninstall_puts_them_back(monkeypatch):
    import mlx_vlm.models.qwen3_vl.vision as vision

    original = vision.ensure_fused_sdpa

    class Caps:
        nax = True

    monkeypatch.setattr(gpu_probe, "caps", lambda: Caps())
    try:
        assert "mlx_vlm.models.qwen3_vl.vision" in vision_head_pad.install()
        assert vision.ensure_fused_sdpa is not original
        assert vision_head_pad.install() == []
    finally:
        vision_head_pad.uninstall()
    assert vision.ensure_fused_sdpa is original


def test_nothing_is_rebound_without_nax(monkeypatch):
    class Caps:
        nax = False

    monkeypatch.setattr(gpu_probe, "caps", lambda: Caps())
    assert vision_head_pad.install() == []
