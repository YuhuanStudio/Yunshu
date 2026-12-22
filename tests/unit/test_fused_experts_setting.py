"""The fused expert kernels are the default on the generic serving plan (Qwen3-Omni A/B fixmodm7-fusedexp4-omni): no flag, the install is gated by the plan."""

from pathlib import Path

from yunshu_engine import settings

ROOT = Path(__file__).resolve().parents[2]


def test_there_is_no_fused_experts_flag_any_more():
    assert "YUNSHU_FUSED_EXPERTS" not in settings.REGISTRY


def test_the_serving_install_runs_on_the_generic_plan_only():
    # source-scan: the install runs on a loaded model (GPU); the guard checks the call sits under the generic plan
    source = (ROOT / "python" / "yunshu_engine" / "serving_kernels.py").read_text()
    gate = source.index("if plan is ServingPlan.NONE:")
    assert "mlp_experts.install(lm)" in source[gate : gate + 400]
    assert "YUNSHU_FUSED_EXPERTS" not in source


def test_the_drafters_routed_layers_get_the_load_self_test_too():
    # source-scan: the drafter's own routed blocks are outside the language model; without a verdict they lose the
    # grouped prefill path (served counter moe_prefill_grouped.declined.not_certified, job 1223-013206)
    source = (ROOT / "python" / "yunshu_engine" / "serving_kernels.py").read_text()
    assert "moe_prefill.certify_model(drafter)" in source
