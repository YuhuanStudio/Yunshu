"""Rendering a kernel source or reading the q/k eps form must not install the lossless default (a hidden global patch)."""

import pytest

pytest.importorskip("mlx_vlm")


def test_render_and_kind_leave_normalize_qk_alone():
    from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet

    from yunshu_engine.kernels import gdn_qk_eps

    before = Qwen3_5GatedDeltaNet.__dict__.get("_normalize_qk")
    gdn_qk_eps.qk_norm_kind.cache_clear()
    gdn_qk_eps.render("x __QK_RMS_EPS__", "float(DK)")
    gdn_qk_eps.qk_norm_kind()
    gdn_qk_eps.expression()
    assert Qwen3_5GatedDeltaNet.__dict__.get("_normalize_qk") is before
    assert not getattr(Qwen3_5GatedDeltaNet, "_yunshu_lossless_qk_default", False) or before is not None
