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


def test_the_qsa_kernels_keep_no_private_counter_dicts():
    # source-scan: their engagement and declines go through engagement / kernels.select, where the status route reads them
    import ast

    kernels = ROOT / "python" / "yunshu_engine" / "arch" / "qwen4" / "kernels"
    for path in [*sorted(kernels.glob("qsa_*.py")), *kernels.glob("qwen4_attn_*.py")]:
        names = {
            getattr(t, "id", "")
            for node in ast.parse(path.read_text()).body
            if isinstance(node, (ast.Assign, ast.AnnAssign))
            for t in getattr(node, "targets", [getattr(node, "target", None)])
        }
        assert not names & {"COUNTS", "PLANNED", "STATS"}, path.name


def test_bump_and_value_are_the_cheap_counters_since_the_last_reset():
    from yunshu_engine import engagement

    engagement.reset()
    engagement.bump("test.counter")
    engagement.bump("test.counter", 4)
    assert engagement.value("test.counter") == 5
    assert engagement.snapshot()["test.counter"]["count"] == 5
    engagement.reset()
    assert engagement.value("test.counter") == 0


def test_a_counter_first_bumped_inside_untraced_reads_zero_after_it():
    from yunshu_engine import engagement

    engagement.reset()
    with engagement.untraced():
        engagement.bump("test.first_seen_inside_untraced")
    assert engagement.value("test.first_seen_inside_untraced") == 0
    assert "test.first_seen_inside_untraced" not in engagement.snapshot()


def test_constant_counters_keep_their_cell_at_the_site():
    # source-scan: a per-layer decode site pays one list add, not a name lookup per call (B-510)
    import re

    engine = ROOT / "python" / "yunshu_engine"
    found = [
        f"{p.relative_to(engine)}"
        for p in engine.rglob("*.py")
        if p.name != "engagement.py"
        and re.search(r'engagement\.(bump|value)\(\s*"', p.read_text())
    ]
    assert not found, found
