"""nax_raw instantiates ``qmm_t_nax_tgp_impl`` for both header ABIs (MLX 0.32.3 and MLX main with ``k_end`` + ``U``)."""

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine.kernels import nax_raw  # noqa: E402

OLD = "METAL_FUNC void qmm_t_nax_tgp_impl(\n const device uint32_t* w,\n const constant int& M,\n uint3 tid) {"
NEW = (
    "METAL_FUNC void qmm_t_nax_tgp_impl(\n const device uint32_t* w,\n const constant int& M,\n"
    " const int k_end,\n uint3 tid) {"
)


def test_k_end_is_detected_from_the_header():
    assert nax_raw._tgp_impl_has_k_end("x" * 5000 + NEW) is True
    assert nax_raw._tgp_impl_has_k_end("const int k_end;\n" + OLD) is False


def test_a_header_without_the_function_fails_loudly():
    with pytest.raises(RuntimeError):
        nax_raw._tgp_impl_has_k_end("no kernel here")
