"""Rendering a kernel source or reading the q/k eps form must not install the lossless default (a hidden global patch)."""

import pytest

pytest.importorskip("mlx_vlm")


def test_render_and_kind_leave_normalize_qk_alone(monkeypatch):
    from mlx_vlm.models.qwen3_5.language import Qwen3_5GatedDeltaNet as cls

    from yunshu_engine.kernels import gdn_qk_eps

    def upstream(
        self, q, k
    ):  # stands in for the stock method: always start from "not installed"
        return q, k

    monkeypatch.setattr(cls, "_normalize_qk", upstream)
    monkeypatch.setattr(cls, "_yunshu_lossless_qk_default", False, raising=False)
    gdn_qk_eps.qk_norm_kind.cache_clear()
    try:
        gdn_qk_eps.render("x __QK_RMS_EPS__", "float(DK)")
        gdn_qk_eps.qk_norm_kind()
        gdn_qk_eps.expression()
        assert cls.__dict__["_normalize_qk"] is upstream
        assert cls._yunshu_lossless_qk_default is False
    finally:
        gdn_qk_eps.qk_norm_kind.cache_clear()
