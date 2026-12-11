"""The fused Qwen4ExpRMSNorm port: same math as upstream's decomposed graph (fp32 accumulate, one final
rounding), the fp32 1+weight scale cached per weight identity, install/uninstall restores upstream."""

import pytest

mx = pytest.importorskip("mlx.core")
np = pytest.importorskip("numpy")

from yunshu_engine.arch.qwen4.kernels import fused_rms_norm as frn  # noqa: E402

language = pytest.importorskip(
    "mlx_vlm.models.qwen4_exp.language",
    reason="the installed mlx-vlm has no Qwen4 language module",
)

Qwen4ExpRMSNorm = language.Qwen4ExpRMSNorm


@pytest.fixture(autouse=True)
def cpu_and_patch():
    previous = mx.default_device()
    mx.set_default_device(mx.cpu)
    assert frn.install() is True
    assert frn.install() is True  # idempotent
    yield
    frn.uninstall()
    mx.set_default_device(previous)


def _norm(dim, group_size=None, eps=1e-6, seed=0):
    mx.random.seed(seed)
    norm = Qwen4ExpRMSNorm(dim, group_size=group_size, eps=eps)
    norm.weight = (mx.random.normal((dim,)) * 0.1).astype(mx.bfloat16)
    return norm


def _x(shape, seed):
    mx.random.seed(seed)
    return mx.random.normal(shape).astype(mx.bfloat16)


def _reference(x, weight, group_size, eps):
    """fp64 reference of x * rsqrt(mean(x*x) + eps) * (1 + w) over the (group) axis."""
    xf = np.asarray(x.astype(mx.float32).tolist(), dtype=np.float64)
    wf = np.asarray(weight.astype(mx.float32).tolist(), dtype=np.float64)
    if group_size is None:
        inv = 1.0 / np.sqrt((xf * xf).mean(axis=-1, keepdims=True) + eps)
        return xf * inv * (1.0 + wf)
    g = xf.reshape(*xf.shape[:-1], -1, group_size)
    inv = 1.0 / np.sqrt((g * g).mean(axis=-1, keepdims=True) + eps)
    return (g * inv * (1.0 + wf.reshape(-1, group_size))).reshape(xf.shape)


def _flat(a):
    return np.asarray(a, dtype=np.float64).reshape(-1)


def _check(got, want, x, weight, group_size, eps):
    """The fused output equals upstream's within one bf16 rounding and sits near the fp64 reference."""
    assert got.shape == want.shape
    assert got.dtype == want.dtype == mx.bfloat16
    gf, wf = got.astype(mx.float32), want.astype(mx.float32)
    diff = float(mx.max(mx.abs(gf - wf)))
    ulp = 2.0**-7 * float(mx.max(mx.abs(wf))) + 1e-9
    assert diff <= ulp, f"deviates from upstream by {diff} > {ulp}"
    ref = _reference(x, weight, group_size, eps).reshape(-1)
    dev = float(np.max(np.abs(_flat(got.astype(mx.float32).tolist()) - ref)))
    assert dev < 0.02, f"deviates from the fp64 reference by {dev}"


@pytest.mark.parametrize("shape", [(128,), (2, 7, 128), (5, 128)])
def test_plain_matches_upstream_math(shape):
    norm = _norm(128, seed=1)
    x = _x(shape, seed=2)
    _check(
        norm(x),
        language._qwen4_rms_norm(None, norm.eps)(x, norm.weight),
        x,
        norm.weight,
        None,
        norm.eps,
    )


def test_grouped_matches_upstream_math():
    norm = _norm(8192, group_size=2048, seed=3)
    x = _x((2, 8192), seed=4)
    _check(
        norm(x),
        language._qwen4_rms_norm(2048, norm.eps)(x, norm.weight),
        x,
        norm.weight,
        2048,
        norm.eps,
    )


def test_scale_is_cached_per_weight_identity():
    norm = _norm(128, seed=5)
    x = _x((2, 128), seed=6)
    first = norm(x)
    cached = norm.__dict__.get("_yunshu_norm_scale")
    assert cached is not None and cached[0] is norm.weight
    again = norm(x)
    assert norm.__dict__["_yunshu_norm_scale"] is cached  # same array: no rebuild
    assert mx.array_equal(first, again)
    new_weight = (norm.weight + mx.ones_like(norm.weight) * 0.5).astype(mx.bfloat16)
    norm.weight = new_weight
    moved = norm(x)
    assert norm.__dict__["_yunshu_norm_scale"][0] is new_weight  # reload rebuilds
    assert not mx.array_equal(first, moved)


def test_uninstall_restores_upstream_call():
    frn.uninstall()
    try:
        assert not getattr(Qwen4ExpRMSNorm.__call__, "_yunshu_fused_norm", False)
        norm = _norm(128, seed=7)
        x = _x((2, 128), seed=8)
        got = norm(x).astype(mx.float32)
        want = language._qwen4_rms_norm(None, norm.eps)(x, norm.weight).astype(
            mx.float32
        )
        assert mx.allclose(got, want, rtol=0.02, atol=0.02)
    finally:
        assert frn.install() is True
