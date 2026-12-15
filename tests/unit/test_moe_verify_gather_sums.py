"""Yunshu's promoted bias sums in the gathered qmv header equal omlx's MLX 0.32.4 transcription
(omlx 94363f89: every operand of a multi-term sum is cast to float before the additions), and the
gathered kernel keeps requiring N % 8 == 0 whatever the ordinary qmv rule says."""

import re

from yunshu_engine.kernels import select
from yunshu_engine.kernels.omlx import moe_verify_gather as gather
from yunshu_engine.kernels.qmv_compat import stock_load_vector

FOUR = "sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]);"
EIGHT = (
    "sum += float(x[i]) + float(x[i + 1]) + float(x[i + 2]) + float(x[i + 3]) + "
    "float(x[i + 4]) + float(x[i + 5]) + float(x[i + 6]) + float(x[i + 7]);"
)


def _sums(header):
    return [" ".join(s.split()) for s in re.findall(r"sum \+= .*?;", header, re.DOTALL)]


def test_promoted_sums_match_the_upstream_transcription():
    sums = _sums(stock_load_vector(gather._BASE_HEADER, True))
    # load_vector and load_vector_safe: 2/4/6-bit four-term sums, 3/5-bit eight-term sums, 8-bit single term
    assert sums.count(FOUR) == 6  # 2-bit, 4-bit and 6-bit, in both functions
    assert sums.count(EIGHT) == 4  # 3-bit and 5-bit, in both functions
    assert [s for s in sums if s not in (FOUR, EIGHT)] == ["sum += float(x[i]);"] * 2


def test_unpromoted_header_is_the_pre_0_32_4_arithmetic():
    sums = _sums(stock_load_vector(gather._BASE_HEADER, False))
    assert all("float(" not in s for s in sums)


def test_gathered_kernel_still_requires_n_multiple_of_8():
    # the ordinary-qmv rule drops the N % 8 condition on 0.32.4 (f8aaf49d); the gathered one keeps it,
    # and the registry rule checks it on its own, so an N = 12 weight is never routed here
    import mlx.core as mx

    def linear(n):
        class Weight:
            shape = (4, n, 64)
            ndim = 3

        class Scales:
            shape = (4, n, 1)
            dtype = mx.bfloat16

        parts = {"weight": Weight(), "scales": Scales(), "biases": Scales()}
        return type("L", (dict,), {"bits": 4, "group_size": 64, "mode": "affine"})(
            parts
        )

    def ok(n):
        return select.accepts(
            "moe.verify_gather", "switch", (), mx.bfloat16, None, linear=linear(n)
        )

    assert ok(16) is True
    assert ok(12) is False


def test_two_and_three_bit_gather_equals_gather_qmm_and_the_served_gate_refuses_them():
    # the header had load_vector for 2 / 3 bits but no qdot branch (the dot stayed 0): the gather rule never routed those
    # widths here (_BITS is 4/5/6/8), so no served path hit it; the transcription now matches stock for blocks/mlp_experts
    import mlx.core as mx
    import mlx.nn as nn
    import pytest
    from mlx_lm.models.switch_layers import SwitchLinear

    assert 2 not in gather._BITS and 3 not in gather._BITS
    if not mx.metal.is_available():
        pytest.skip("Metal kernels")
    for bits, group in ((2, 64), (3, 32)):
        mx.random.seed(1)
        sl = SwitchLinear(512, 512, 8, bias=False)
        sl.set_dtype(mx.bfloat16)
        holder = nn.Module()
        holder.sl = sl
        nn.quantize(holder, group_size=group, bits=bits)
        lin = holder.sl
        mx.eval(lin.parameters())
        x = mx.random.normal((3, 512)).astype(mx.bfloat16)
        rhs = mx.array([1, 5, 2, 7, 0, 3], dtype=mx.uint32)
        want = mx.gather_qmm(
            x[:, None, None, :],
            lin.weight,
            lin.scales,
            lin.biases,
            rhs_indices=rhs.reshape(3, 2),
            transpose=True,
            group_size=group,
            bits=bits,
        ).reshape(6, 512)
        got = gather.gather_qmv(lin, x, rhs, 2)
        assert mx.array_equal(got, want), f"bits={bits}"


def test_expert_offsets_are_computed_in_size_t():
    # omlx 6d1f0dac (#5443): an expert stack can pass 2 GiB, so the gather's expert offsets
    # need 64 bits. The signed int product was source-level overflow (the Metal compiler
    # already widened it, so the fix changes no output); the q4 loader runs the same source.
    src = " ".join(gather._SOURCE.split())
    assert "const size_t expert = size_t(rhs[pair]);" in src
    assert "const int expert = int(rhs[pair]);" not in src
