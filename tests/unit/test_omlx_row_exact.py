"""Row-exact verify (oMLX d403e460): verify rows equal one-row serial decode.

Small GPU checks (tiny shapes, seconds): each row of the row-exact projection
equals ``quantized_matmul`` of that row alone (4- and 5-bit), and the row-exact
causal attention equals a one-row SDPA call per row across MLX's 1024-key
plan switch. Also records whether the non-row-exact verify attention (the one
the batch-invariant mode uses) matches serial decode there.
"""

import mlx.core as mx
import mlx.nn as nn
import pytest

from yunshu_engine.kernels import select

pytestmark = pytest.mark.skipif(not mx.metal.is_available(), reason="needs Metal")


def _qlinear(k, n, bits, seed):
    mx.random.seed(seed)
    lin = nn.Linear(k, n, bias=False)
    lin.weight = (mx.random.normal((n, k)) * 0.02).astype(mx.bfloat16)
    return nn.QuantizedLinear.from_linear(lin, group_size=64, bits=bits)


@pytest.mark.parametrize(
    "k, n, bits, expected",
    [
        (5120, 17408, 4, True),
        (5120, 17408, 5, True),
        (768, 1024, 8, True),  # 8-bit block is 256 wide
        (1280, 1024, 6, True),  # 6-bit block is 256 wide
        (768, 1024, 4, False),  # 4-bit block is 512 wide
        (1280, 1024, 5, False),
        (2560, 12, 4, False),  # N % 8
    ],
)
def test_qmv_fast_layout_rule(k, n, bits, expected):
    from yunshu_engine.kernels.omlx.moe_verify_gather import qmv_fast_layout
    from yunshu_engine.kernels.qmv_compat import FLOAT_SUMS

    if n % 8 and FLOAT_SUMS:
        expected = True
    assert qmv_fast_layout(k, n, bits) is expected


@pytest.mark.parametrize("k, bits", [(768, 8), (1280, 6), (768, 4), (1280, 5)])
def test_row_exact_projection_off_512_blocks(k, bits):
    from yunshu_engine.kernels.omlx import row_exact_qmv

    lin = _qlinear(k, 1024, bits, seed=k + bits)
    x = (mx.random.normal((1, 4, k)) * 0.5).astype(mx.bfloat16)
    out = row_exact_qmv.quantized_linear(lin, x)
    for r in range(4):
        assert mx.array_equal(out[:, r : r + 1, :], lin(x[:, r : r + 1, :])).item()


@pytest.mark.parametrize("bits", [2, 3, 4, 5])
@pytest.mark.parametrize("rows", [2, 5, 8])
def test_row_exact_projection_matches_one_row_decode(bits, rows):
    from yunshu_engine.kernels.omlx import row_exact_qmv

    lin = _qlinear(1024, 512, bits, seed=bits * 10 + rows)
    x = (mx.random.normal((1, rows, 1024)) * 0.5).astype(mx.bfloat16)
    # the shared kernel must take the layout (a per-row fallback is trivially exact)
    assert select.accepts(
        row_exact_qmv._OP, "kernel", x.shape, x.dtype, None, linear=lin
    ), bits
    out = row_exact_qmv.quantized_linear(lin, x)
    for r in range(rows):
        ref = lin(x[:, r : r + 1, :])
        assert mx.array_equal(out[:, r : r + 1, :], ref).item(), f"row {r}"


@pytest.mark.parametrize(
    "mode, bits, k",
    [("mxfp8", 8, 256), ("mxfp8", 8, 1024), ("mxfp4", 4, 512), ("mxfp4", 4, 2048)],
)
@pytest.mark.parametrize("n", [512, 12])
@pytest.mark.parametrize("rows", [2, 3, 5, 8])
def test_row_exact_fp_projection_matches_one_row_decode(mode, bits, k, n, rows):
    """mxfp4 / mxfp8 (fp_qmv_fast): every row of the shared call equals the stock one-row call, bit for bit."""
    from yunshu_engine.kernels.omlx import row_exact_qmv

    mx.random.seed(k + rows + n)
    lin = nn.Linear(k, n, bias=False)
    lin.weight = (mx.random.normal((n, k)) * 0.05).astype(mx.bfloat16)
    q = nn.QuantizedLinear.from_linear(lin, group_size=32, bits=bits, mode=mode)
    x = (mx.random.normal((1, rows, k)) * 0.5).astype(mx.bfloat16)
    if n % 8 and not row_exact_qmv.qmv_fast_layout(k, n, bits):
        pytest.skip("partial rows need the float-sums MLX build")
    assert select.accepts(
        row_exact_qmv._OP, "kernel", x.shape, x.dtype, None, linear=q
    ), mode
    out = row_exact_qmv.quantized_linear(q, x)
    for r in range(rows):
        assert mx.array_equal(out[:, r : r + 1, :], q(x[:, r : r + 1, :])).item(), (
            f"row {r}"
        )


def _one_row_reference(q, k, v, scale, r):
    q_len, kv_len = q.shape[-2], k.shape[-2]
    end = kv_len - (q_len - 1 - r)
    return mx.fast.scaled_dot_product_attention(
        q[..., r : r + 1, :], k[..., :end, :], v[..., :end, :], scale=scale
    )


def _attention_inputs(kv_len, q_len=7, hq=6, hk=1, d=256, seed=0):
    mx.random.seed(seed)
    q = mx.random.normal((1, hq, q_len, d)).astype(mx.bfloat16)
    k = mx.random.normal((1, hk, kv_len, d)).astype(mx.bfloat16)
    v = mx.random.normal((1, hk, kv_len, d)).astype(mx.bfloat16)
    return q, k, v, d**-0.5


@pytest.mark.parametrize("kv_len", [600, 1027, 1030])
def test_row_exact_attention_matches_one_row_decode(kv_len):
    from yunshu_engine.kernels.omlx import verify_sdpa_split as s

    q, k, v, scale = _attention_inputs(kv_len)
    limit = s._eligible(q, k, None)  # the vector-kernel row budget, as in use
    assert limit > 0
    out = s._row_exact_causal_sdpa(q, k, v, scale, limit=limit)
    for r in range(q.shape[-2]):
        ref = _one_row_reference(q, k, v, scale, r)
        assert mx.array_equal(out[..., r : r + 1, :], ref).item(), f"row {r}"


def test_non_row_exact_verify_attention_vs_serial_decode():
    """Evidence for the report: the verify attention the batch-invariant mode
    uses (gqa / chunked kernels) is not guaranteed bit-equal to serial decode.
    This test does not fail on a mismatch; it records the count."""
    from yunshu_engine.kernels.omlx import verify_sdpa_split as s

    mismatches = {}
    for kv_len in (600, 1030, 4200):
        q, k, v, scale = _attention_inputs(kv_len, seed=1)
        paths = {
            "chunked": s._chunked_causal_sdpa(q, k, v, scale, s._eligible(q, k, None))
        }
        if s._gqa_ready():
            paths["gqa"] = s._gqa_causal_sdpa(q, k, v, scale)
        for name, out in paths.items():
            bad = sum(
                not mx.array_equal(
                    out[..., r : r + 1, :], _one_row_reference(q, k, v, scale, r)
                ).item()
                for r in range(q.shape[-2])
            )
            mismatches[(name, kv_len)] = bad
    print("non-row-exact verify rows != serial decode:", mismatches)


@pytest.mark.parametrize("bits", [4, 5, 6, 8])
@pytest.mark.parametrize("n", [1, 3, 7, 9, 12])
def test_partial_fast_row_exact_matches_stock(bits, n):
    from yunshu_engine.kernels.omlx import row_exact_qmv

    lin = _qlinear(1024, n, bits, seed=bits * 100 + n)
    x = mx.random.normal((1, 3, 1024)).astype(mx.bfloat16)
    out = row_exact_qmv.quantized_linear(lin, x)
    for r in range(3):
        assert mx.array_equal(out[:, r : r + 1], lin(x[:, r : r + 1])).item()


@pytest.mark.parametrize("q_len", [2, 3, 4])
@pytest.mark.parametrize("kv_len", [1000, 1025, 2000])
def test_flash_next_verify_attention_matches_serial_decode(monkeypatch, kv_len, q_len):
    """2026-11-11 (oMLX d403e4605): Flash-Next dense positions verify through this seam; with the
    model row-exact switch every verify row equals its one-row decode (gqa 12, hd 256)."""
    from yunshu_engine.kernels.omlx import verify_sdpa_split as s

    q, k, v, scale = _attention_inputs(kv_len, q_len=q_len, hq=24, hk=2, seed=3)
    limit = s._eligible(q, k, None)
    assert limit > 0
    monkeypatch.setattr(s, "_MODEL_ROW_EXACT", True)
    out = s.verify_attention(q, k, v, scale, limit)
    for r in range(q_len):
        ref = _one_row_reference(q, k, v, scale, r)
        assert mx.array_equal(out[..., r : r + 1, :], ref).item(), f"row {r}"


def test_flash_next_default_verify_attention_differs_somewhere():
    """The fails-before evidence: without the switch some Flash-Next-shaped verify row differs."""
    from yunshu_engine.kernels.omlx import verify_sdpa_split as s

    bad = 0
    for kv_len in (1000, 1025, 2000):
        for q_len in (2, 3, 4):
            q, k, v, scale = _attention_inputs(kv_len, q_len=q_len, hq=24, hk=2, seed=3)
            s._MODEL_ROW_EXACT = False
            out = s.verify_attention(q, k, v, scale, s._eligible(q, k, None))
            bad += sum(
                not mx.array_equal(
                    out[..., r : r + 1, :], _one_row_reference(q, k, v, scale, r)
                ).item()
                for r in range(q_len)
            )
    print("Flash-Next default verify rows != serial decode:", bad)
    assert bad > 0
