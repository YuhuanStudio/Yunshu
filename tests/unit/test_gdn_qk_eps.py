"""GDN q/k norm epsilon follows the installed mlx-vlm (b8bf04c) and ScaledQuantizedLinear rows (63fc979).

CPU-only. The fused Metal kernels take their epsilon text from ``gdn_qk_eps``; Metal parity of the
fused norm against stock after the 0.7.10 bump is on the Mac verification list.
"""

import mlx.core as mx
import numpy as np
import pytest

from yunshu_engine.kernels import gdn_prefill, gdn_qk_eps
from yunshu_engine.kernels.omlx import gdn_prework as prework


@pytest.fixture(autouse=True)
def _lossless_default_installed():
    """The round driver installs the lossless q/k norm default before any model compute; these tests measure THAT function. Without the
    install the class carries mlx-vlm's own norm (0.7.12: per-head-dim epsilon), which the tests passed against only when an earlier test in
    the same worker had installed it and never restored it (run alone, five failed). Install here, restore after."""
    # a test may monkeypatch the module attribute: clear the real cache, not that
    real_kind = gdn_qk_eps.qk_norm_kind
    real_kind.cache_clear()
    gdn_qk_eps.install_lossless_default()
    real_kind.cache_clear()
    yield
    gdn_qk_eps._PATCHES.restore()
    gdn_qk_eps._POLICY["lossless"] = False
    real_kind.cache_clear()


def _stock(q, k):
    from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

    module = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
    gdn_qk_eps.install_lossless_default(module)
    return module._normalize_qk(q, k)


def test_eps_matches_installed_upstream_function_exactly():
    kind = gdn_qk_eps.qk_norm_kind()
    assert kind is not None
    eps = gdn_qk_eps.qk_norm_eps(128)
    x = mx.random.normal((1, 5, 3, 128)) * 1e-3
    inv = 128**-0.5
    # both sides on the CPU stream (as gdn_qk_eps measures): Metal's fused rms_norm differs from the CPU's bits
    with mx.stream(mx.cpu):
        q, k = _stock(x, x * 2)
        assert mx.array_equal(q, (inv**2) * mx.fast.rms_norm(x, None, eps)).item()
        assert mx.array_equal(k, inv * mx.fast.rms_norm(x * 2, None, eps)).item()
    # The upgrade preserves the reviewed v0.7.8 model arithmetic by default.
    assert kind == gdn_qk_eps.FIXED


@pytest.mark.parametrize(
    "eps_fn, kind",
    [
        (lambda d: 1e-6, "fixed"),
        (lambda d: 1e-6 / d, "per_head_dim"),
    ],
)
def test_measure_recognises_both_upstream_forms(eps_fn, kind):
    def normalize(q, k):
        s = k.shape[-1] ** -0.5
        e = eps_fn(k.shape[-1])
        return (s**2) * mx.fast.rms_norm(q, None, e), s * mx.fast.rms_norm(k, None, e)

    assert gdn_qk_eps.measure(normalize) == kind


def test_measure_rejects_unknown_eps():
    def normalize(q, k):
        s = k.shape[-1] ** -0.5
        return (s**2) * mx.fast.rms_norm(q, None, 1e-5), s * mx.fast.rms_norm(
            k, None, 1e-5
        )

    assert gdn_qk_eps.measure(normalize) is None


def test_expression_text_is_float32_exact():
    fixed = gdn_qk_eps.expression(128, "fixed")
    per = gdn_qk_eps.expression(128, "per_head_dim")
    assert np.float32(float(fixed[:-1])) == np.float32(1e-6)
    assert np.float32(float(per[:-1])) == np.float32(1e-6) / np.float32(128)
    assert gdn_qk_eps.expression("float(DK)", "per_head_dim") == "(1e-06f / float(DK))"
    assert gdn_qk_eps.expression("float(DK)", "fixed") == fixed


def test_kernel_sources_carry_the_measured_epsilon(monkeypatch):
    assert gdn_qk_eps.MARKER in gdn_prefill._NORM_SCALE_SOURCE
    assert gdn_qk_eps.MARKER in prework._SOURCE
    for kind in ("fixed", "per_head_dim"):
        monkeypatch.setattr(gdn_qk_eps, "qk_norm_kind", lambda kind=kind: kind)
        fused = gdn_qk_eps.render(gdn_prefill._NORM_SCALE_SOURCE)
        arm = gdn_qk_eps.render(prework._SOURCE, "float(DK)")
        assert gdn_qk_eps.MARKER not in fused + arm
        assert f"ss / 128.0f + {gdn_qk_eps.expression(128, kind)}" in fused
        assert f"sumsq / float(DK) + {gdn_qk_eps.expression('float(DK)', kind)}" in arm
    # L2 arms keep mlx-lm's sum + 1e-6
    assert "T(1e-6f)" in prework._SOURCE


@pytest.mark.parametrize("dtype", [mx.float32, mx.bfloat16])
@pytest.mark.parametrize("head_dim", [64, 128])
def test_default_norm_preserves_pre_upgrade_arithmetic(dtype, head_dim):
    # Qualification happens before compiling fused prefill/verify kernels.
    gdn_qk_eps.qk_norm_kind()
    x = mx.full((1, 3, 2, head_dim), 1e-3, dtype=dtype)
    with mx.stream(mx.cpu):
        q, k = _stock(x, x)
        inv = head_dim**-0.5
        assert mx.array_equal(q, (inv**2) * mx.fast.rms_norm(x, None, 1e-6)).item()
        assert mx.array_equal(k, inv * mx.fast.rms_norm(x, None, 1e-6)).item()
