"""MS-143: output parity of the omlx verify-shape Metal kernels (kernels/omlx/verify_qmm.py) against their reference ops on small shapes.

The kernels are built for row-invariance, not for bit equality with stock qmm, so the quantized projections are held to the
dequantized float32 matmul within the bf16 / fp16 rounding of the output; ``add_rms_norm`` documents bit equality with the
separate MLX ops and is held to it. Runs on the M3 (``m3run``); skipped where MLX or Metal is missing."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
nn = pytest.importorskip("mlx.nn")

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")

from yunshu_engine.kernels import select  # noqa: E402
from yunshu_engine.kernels.omlx import verify_qmm as vq  # noqa: E402

DTYPES = [mx.bfloat16, mx.float16]


def _weights(n, k, bits, gs, seed):
    mx.random.seed(seed)
    w = mx.random.normal((n, k)) * 0.05
    w_q, scales, biases = mx.quantize(w, group_size=gs, bits=bits)
    return w_q, scales, biases


def _reference(x, w_q, scales, biases, bits, gs):
    w = mx.dequantize(w_q, scales, biases, group_size=gs, bits=bits)
    return x.astype(mx.float32) @ w.astype(mx.float32).T


def _close(got, want, dtype):
    got = got.astype(mx.float32)
    scale = float(mx.max(mx.abs(want)).item())
    err = float(mx.max(mx.abs(got - want)).item())
    # one output rounding (2^-8 bf16, 2^-11 fp16) plus the bf16 rounding of the dequantized scales, with margin
    tol = (0.03 if dtype == mx.bfloat16 else 0.01) * max(scale, 1e-3)
    assert err <= tol, f"max abs error {err:.5f} over {tol:.5f} (scale {scale:.4f})"


def _x(m, k, dtype, seed):
    mx.random.seed(seed)
    return mx.random.normal((m, k)).astype(dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp16"])
@pytest.mark.parametrize("bits", [4, 8])
@pytest.mark.parametrize("m", [2, 3, 5, 6])
def test_vk_qmm_splitk_matches_dequantized_matmul(m, bits, dtype):
    k, n, gs = 1024, 1024, 64
    w_q, s, b = _weights(n, k, bits, gs, 1)
    s, b = s.astype(dtype), b.astype(dtype)
    x = _x(m, k, dtype, 2)
    got = vq.vk_qmm(x, w_q, s, b, bits=bits, group_size=gs)
    assert got.shape == (m, n) and got.dtype == dtype
    _close(got, _reference(x, w_q, s, b, bits, gs), dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp16"])
@pytest.mark.parametrize("m", [3, 6])
def test_vk_qmm_lm_head_tile_matches_dequantized_matmul(m, dtype):
    k, n, gs = 256, 100096, 64  # N >= 100000 takes the msg tile kernel
    w_q, s, b = _weights(n, k, 4, gs, 3)
    s, b = s.astype(dtype), b.astype(dtype)
    x = _x(m, k, dtype, 4)
    got = vq.vk_qmm(x, w_q, s, b, bits=4, group_size=gs)
    assert got.shape == (m, n)
    _close(got, _reference(x, w_q, s, b, 4, gs), dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp16"])
@pytest.mark.parametrize("bits", [4, 5])
@pytest.mark.parametrize("m", [4, 7, 8])
def test_vk_qmm_sg8_matches_dequantized_matmul(m, bits, dtype):
    k, n, gs = 1024, 1024, 64
    assert select.accepts("verify.qmm", "sg8", (m, k, n), dtype, (bits, gs))
    w_q, s, b = _weights(n, k, bits, gs, 5)
    s, b = s.astype(dtype), b.astype(dtype)
    x = _x(m, k, dtype, 6)
    got = vq.vk_qmm_sg8(x, w_q, s, b, group_size=gs, bits=bits)
    assert got.shape == (m, n)
    _close(got, _reference(x, w_q, s, b, bits, gs), dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp16"])
@pytest.mark.parametrize("m", [7, 9, 16, 24])
def test_vk_qmm_mma_matches_dequantized_matmul(m, dtype):
    k, n, gs, bits = 512, 4096, 64, 4
    assert select.accepts("verify.qmm", "mma", (m, k, n), dtype, (bits, gs))
    w_q, s, b = _weights(n, k, bits, gs, 7)
    s, b = s.astype(dtype), b.astype(dtype)
    x = _x(m, k, dtype, 8)
    got = vq.vk_qmm_mma(x, w_q, s, b, group_size=gs, bits=bits)
    assert got.shape == (m, n)
    _close(got, _reference(x, w_q, s, b, bits, gs), dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp16"])
@pytest.mark.parametrize("m", [4, 8])
def test_vk_swiglu_sg8_matches_silu_gate_times_up(m, dtype):
    k, n, gs, bits = 1024, 1024, 64, 4
    parts = []
    for seed in (9, 10):
        w_q, s, b = _weights(n, k, bits, gs, seed)
        parts.append(
            SimpleNamespace(
                weight=w_q,
                scales=s.astype(dtype),
                biases=b.astype(dtype),
                group_size=gs,
                bits=bits,
            )
        )
    gate, up = parts
    x = _x(m, k, dtype, 11)
    got = vq.vk_swiglu_sg8(x, gate, up)
    g = _reference(x, gate.weight, gate.scales, gate.biases, bits, gs)
    u = _reference(x, up.weight, up.scales, up.biases, bits, gs)
    want = (g * mx.sigmoid(g)) * u
    assert got.shape == (m, n)
    _close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES, ids=["bf16", "fp16"])
@pytest.mark.parametrize("rows", [1, 3])
def test_add_rms_norm_is_bit_equal_to_the_separate_ops(rows, dtype):
    d = 4160  # 4096 < D <= 16384, a multiple of 64
    mx.random.seed(12)
    a = (mx.random.normal((rows, d)) * 2).astype(dtype)
    b = mx.random.normal((rows, d)).astype(dtype)
    norm = nn.RMSNorm(d, eps=1e-6)
    norm.weight = (1 + 0.1 * mx.random.normal((d,))).astype(dtype)
    assert select.accepts(
        "verify.add_rms", "fused", a.shape, a.dtype, None, b=b, norm=norm
    )
    s_out, n_out, xs_out = vq.add_rms_norm(a, b, norm)
    s_ref = a + b
    n_ref = norm(s_ref)
    u16 = mx.uint16
    assert mx.array_equal(s_out.view(u16), s_ref.view(u16)).item()
    assert mx.array_equal(n_out.view(u16), n_ref.view(u16)).item()
    sums = n_ref.astype(mx.float32).reshape(rows, d // 64, 64).sum(axis=-1)
    assert xs_out.shape == (rows, d // 64)
    assert float(mx.max(mx.abs(xs_out - sums)).item()) <= 1e-3 * (
        float(mx.max(mx.abs(sums)).item()) + 1.0
    )
