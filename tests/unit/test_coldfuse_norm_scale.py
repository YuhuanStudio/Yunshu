"""Exact BF16 rounding parity on Qwen GDN prefill shapes (GPU through gpuq)."""

import pytest

mx = pytest.importorskip("mlx.core")
from yunshu_engine.kernels import gdn_prefill  # noqa: E402


@pytest.mark.parametrize("tokens", [1, 64, 128, 512, 1984, 2048])
@pytest.mark.parametrize("heads", [16, 48])
@pytest.mark.parametrize("inverse", [True, False])
def test_rms_scale_exact(tokens, heads, inverse):
    from yunshu_engine.kernels import gdn_qk_eps

    # render() is read-only; the driver installs the default before any forward
    gdn_qk_eps.install_lossless_default()
    gdn_prefill._NORM_SCALE_KERNEL = (
        None  # a kernel rendered earlier in this process may predate the install
    )
    mx.random.seed(tokens + heads)
    x = mx.random.normal((1, tokens, heads, 128)).astype(mx.bfloat16)
    # Input slices in the actual convolution result are strided across heads.
    x = mx.concatenate([x, x], axis=2)[:, :, :heads]
    scale = 128 ** (-1 if inverse else -0.5)
    ref = scale * mx.fast.rms_norm(x, None, 1e-6)
    got = gdn_prefill.fused_norm_scale(x, inverse=inverse)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    assert mx.array_equal(got.view(mx.uint16), ref.view(mx.uint16)).item()


def test_the_owned_body_dispatches_the_fused_norm_on_the_certified_head(monkeypatch):
    from types import SimpleNamespace

    from yunshu_engine.blocks import gdn_split

    monkeypatch.setattr(mx, "default_device", lambda: mx.gpu)

    def lossless_default(self, q, k):
        return "upstream"

    lossless_default._yunshu_lossless_qk = True

    class Layer:
        _normalize_qk = lossless_default

    # a family whose installed norm is not the certified default keeps its own arithmetic
    class OtherNorm:
        def _normalize_qk(self, q, k):
            return "own"

    calls = []
    monkeypatch.setattr(
        gdn_prefill,
        "fused_norm_scale",
        lambda x, *, inverse: calls.append(inverse) or x,
    )
    x = SimpleNamespace(dtype=mx.bfloat16, shape=(1, 64, 16, 128), ndim=4)
    assert gdn_split.normalize_qk(Layer(), x, x) == (x, x)
    assert calls == [True, False]
    calls.clear()
    assert gdn_split.normalize_qk(OtherNorm(), x, x) == "own" and calls == []
    other = SimpleNamespace(dtype=mx.bfloat16, shape=(1, 64, 16, 64), ndim=4)
    # not the certified head: the module's own
    assert gdn_split.normalize_qk(Layer(), other, other) == "upstream"
