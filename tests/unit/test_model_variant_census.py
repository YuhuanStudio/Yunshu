"""Real tiny weights exercise load admission for changed checkpoint geometries on CPU."""

import pytest

from tests.support import cpu_only
from tests.support.model_variant_census import FAMILIES, VARIANTS, audit


@pytest.mark.skipif(
    not cpu_only.requested(),
    reason="the census describes a Mac without the GPU paths: scripts/dev/cputest",
)
@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("variant", VARIANTS)
def test_variant_load_has_no_silent_admission(family, variant, tmp_path):
    result = audit(family, variant, tmp_path)
    expected = (
        "qwen35"
        if family.startswith("qwen3_5")
        else "qwen4"
        if family == "qwen4_exp"
        else "generic"
    )
    assert result["candidate"] == expected
    assert result["layer"] == (
        "qwen4" if family == "qwen4_exp" and variant != "model_type" else "generic"
    )
    if variant == "model_type" and expected in ("qwen35", "qwen4"):
        assert result["counters"]["generic_known_structure_refused"]["count"] == 1
    if expected == "qwen35" and variant != "model_type":
        assert any(
            row["optimisation"] == "packed_layer_device_qualified"
            and row["status"] == "engaged"
            for row in result["decisions"]
        )
    assert result["bytes"] < 200 * 1024**2
    assert all(
        row["status"] == "engaged" or row["reason"] for row in result["decisions"]
    )
    assert any(row["optimisation"].startswith("plan:") for row in result["decisions"])
    for op in ("linear.int_code", "linear.packed", "nax.lane", "attn.prefill"):
        selected = [
            row
            for row in result["decisions"]
            if row["optimisation"].startswith(f"selector:{op}:")
        ]
        assert selected
        assert all("no-impl" not in row["reason"] for row in selected)
        for row in selected:
            if row["status"] == "refused":
                assert f"select_{op}" in result["fallbacks"]
    refusals = result["counters"].get("lane_projection_refused", {}).get("count", 0)
    skipped = [
        row
        for row in result["decisions"]
        if row["optimisation"].startswith("lane_projection:")
    ]
    assert refusals == len(skipped)

    layouts = [
        row
        for row in result["decisions"]
        if row["optimisation"].startswith("lane_layout:")
    ]
    assert layouts, "tiny checkpoint must exercise real quantized projections"
    if variant == "bits":
        assert all(
            row["status"] == "refused" and "bits=8 group_size=32" in row["reason"]
            for row in layouts
        )
    assert all(
        value == "engaged" or value.startswith("excluded:")
        for value in result["path_matrix_declarations_only"].values()
    )
    if variant == "experts" and family in ("gemma3", "gemma4", "qwen3_5_text"):
        assert not any(
            row["optimisation"] == "fused_experts_install"
            and row["status"] == "engaged"
            for row in result["decisions"]
        )


def test_expert_install_refusal_is_logged_and_counted(caplog):
    import mlx.nn as nn
    from mlx_lm.models.switch_layers import SwitchGLU

    from yunshu_engine import engagement, fallbacks
    from yunshu_engine.blocks import mlp_experts

    model = nn.Module()
    model.experts = SwitchGLU(64, 64, 4)
    engagement.reset()
    fallbacks.reset()
    result = mlp_experts.install(model)
    assert result == {"fused_experts": 0, "refused": {"not-affine": 1}}
    assert "rule=not-affine" in caplog.text
    assert engagement.snapshot()["fused_experts_refused"]["count"] == 1
    assert fallbacks.counts()["fused_experts_refused"]["count"] == 1


@pytest.mark.parametrize(
    "nax,mode,property_name", [(False, "step", "NAX"), (True, "off", "prefill_gdn")]
)
def test_qwen4_split_refusal_is_logged_and_counted(
    nax, mode, property_name, monkeypatch, caplog
):
    from yunshu_engine import engagement, fallbacks
    from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks
    from yunshu_engine.kernels import nax_prefill

    monkeypatch.setattr(nax_prefill, "enable", lambda: nax)
    monkeypatch.setenv("YUNSHU_PREFILL_GDN", mode)
    engagement.reset()
    fallbacks.reset()
    with caplog.at_level("INFO"):
        assert Qwen4Hooks().install_split_prefill(None) is None
    said = [r for r in caplog.records if property_name in r.getMessage()]
    # hardware this Mac does not have is no warning, a setting that turns a kernel off is one
    assert [r.levelname for r in said] == ["WARNING" if nax else "INFO"]
    assert engagement.snapshot()["qwen4_split_prefill_refused"]["count"] == 1
    assert property_name in fallbacks.counts()["qwen4_split_prefill_refused"]["first"]
