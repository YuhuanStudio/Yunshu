"""Flash-Next keeps its own q/k norm in a split prefill segment (cut 2 regression: 3 of 10 ab identity streams changed).

Root cause: ``Qwen4ExpGatedDeltaNet`` OVERRIDES ``_normalize_qk`` with a true l2 norm (``q * rsqrt(sum(q^2) + 1e-6)``, the eps on the sum),
while the fused norm-scale kernel is the Qwen3.5 rms-norm form (the eps on the mean). The old class-level install on the shared base
class never reached a Flash-Next instance (the subclass method shadowed it); the owned GDN body called the kernel directly and
changed the arithmetic. The body must call the module's own norm unless the installed norm is the lossless default the kernel is
certified against."""

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.qwen4_exp.language")
if mx.default_device() != mx.gpu:  # pragma: no cover
    pytest.skip("the fused kernel needs the GPU", allow_module_level=True)

from mlx_vlm.models.qwen4_exp.language import Qwen4ExpGatedDeltaNet  # noqa: E402

from yunshu_engine.blocks import gdn_split  # noqa: E402


def _inputs():
    mx.random.seed(21)
    # rows of every magnitude: mean(x^2) near the RMS eps (1e-6) is where an eps that differs by a factor of the head width shows
    scale = mx.array([3.0, 1e-2, 1e-3, 3e-4]).reshape(1, 1, 4, 1)
    scale = mx.tile(scale, (1, 1, 4, 1))
    x = (mx.random.normal((1, 96, 16, 128)) * scale).astype(mx.bfloat16)
    y = (mx.random.normal((1, 96, 16, 128)) * scale).astype(mx.bfloat16)
    return x, y


class FlashNextGDN:
    """Stands for a Flash-Next GatedDeltaNet: its norm is the Qwen4 class's own method, unbound."""

    _normalize_qk = Qwen4ExpGatedDeltaNet._normalize_qk


def test_the_owned_body_keeps_flash_nexts_own_norm_bit_for_bit():
    q, k = _inputs()
    want = FlashNextGDN()._normalize_qk(q, k)
    got = gdn_split.normalize_qk(FlashNextGDN(), q, k)
    mx.eval(*want, *got)
    for a, b in zip(want, got, strict=True):
        assert mx.array_equal(a.view(mx.uint16), b.view(mx.uint16)).item()
