"""MLP probe table (MODM DESIGN section 2, M-5/M-6). Pure python: SimpleNamespace fakes, no mlx."""

import ast
import inspect
from types import SimpleNamespace

from yunshu_engine.arch.plan import BlockChoice
from yunshu_engine.arch.plan_probes import mlp as mlp_probe
from yunshu_engine.arch.plan_probes.mlp import mlp_kind


def _dense():
    return SimpleNamespace(gate_proj=object(), up_proj=object(), down_proj=object())


def _moe():
    return SimpleNamespace(switch_mlp=object(), gate=object())


def _moe_cfg(**extra):
    return {"n_routed_experts": 8, **extra}


def test_routed_moe_when_experts_and_switch_mlp():
    got = mlp_kind(_moe(), _moe_cfg(), 0)
    assert got == BlockChoice("routed_moe", split_invariant=False)


def test_num_experts_key_also_selects_routed_moe():
    got = mlp_kind(_moe(), {"num_experts": 4}, 3)
    assert got.kind == "routed_moe"


def test_moe_config_without_switch_mlp_is_other():
    module = SimpleNamespace(gate_proj=object(), up_proj=object(), down_proj=object())
    got = mlp_kind(module, _moe_cfg(), 0)
    assert got == BlockChoice(
        "other", split_invariant=False, unsupported="routed experts without switch_mlp"
    )


def test_dense_swiglu_without_moe_config():
    got = mlp_kind(_dense(), {"hidden_act": "silu"}, 0)
    assert got == BlockChoice("swiglu_dense", split_invariant=False)


def test_dense_layers_below_first_k_dense_replace_are_swiglu_dense():
    cfg = _moe_cfg(first_k_dense_replace=2, hidden_act="silu")
    assert mlp_kind(_dense(), cfg, 0).kind == "swiglu_dense"
    assert mlp_kind(_dense(), cfg, 1).kind == "swiglu_dense"
    assert mlp_kind(_moe(), cfg, 2).kind == "routed_moe"


def test_mlp_only_layers_are_never_routed():
    cfg = _moe_cfg(mlp_only_layers=(1,), hidden_act="silu")
    assert mlp_kind(_dense(), cfg, 1).kind == "swiglu_dense"
    assert mlp_kind(_moe(), cfg, 1) == BlockChoice(
        "other", split_invariant=False, unsupported="MLP is not gate / up / down SwiGLU"
    )
    assert mlp_kind(_moe(), cfg, 0).kind == "routed_moe"


def test_partial_swiglu_is_other_with_dense_wording():
    module = SimpleNamespace(gate_proj=object(), up_proj=object())
    got = mlp_kind(module, {}, 0)
    assert got == BlockChoice(
        "other", split_invariant=False, unsupported="MLP is not gate / up / down SwiGLU"
    )


def test_missing_module_is_other():
    got = mlp_kind(None, {}, 0)
    assert got == BlockChoice(
        "other", split_invariant=False, unsupported="no MLP module"
    )


def test_split_invariant_is_false_everywhere():
    cases = [
        (_moe(), _moe_cfg(), 0),
        (_dense(), {}, 0),
        (None, {}, 0),
        (SimpleNamespace(), {}, 0),
    ]
    for module, cfg, index in cases:
        assert mlp_kind(module, cfg, index).split_invariant is False


def test_source_has_no_model_type_or_class_name_dispatch():
    # source-scan: structure guard, the plan probe must never dispatch on model_type or a class name (absence in source)
    tree = ast.parse(inspect.getsource(mlp_probe))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            assert node.value != "model_type", "probe must not read model_type"
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("__class__", "__name__"), (
                "probe must not compare class names"
            )


def test_decoder_sparse_step_makes_every_nth_layer_routed():
    cfg = _moe_cfg(decoder_sparse_step=2)
    assert mlp_kind(_dense(), cfg, 0).kind == "swiglu_dense"
    assert mlp_kind(_moe(), cfg, 1).kind == "routed_moe"
    assert mlp_kind(_dense(), cfg, 2).kind == "swiglu_dense"
    assert mlp_kind(_moe(), cfg, 3).kind == "routed_moe"


def test_sparse_step_one_or_absent_keeps_every_layer_routed():
    assert mlp_kind(_moe(), _moe_cfg(decoder_sparse_step=1), 0).kind == "routed_moe"
    assert mlp_kind(_moe(), _moe_cfg(), 0).kind == "routed_moe"


def test_fused_gate_up_projection_is_swiglu_fused_dense():
    from types import SimpleNamespace

    module = SimpleNamespace(gate_up_proj=object(), down_proj=object())
    assert mlp_kind(module, {}, 0).kind == "swiglu_fused_dense"
    assert not mlp_kind(module, {}, 0).unsupported


def test_kv_shared_attention_is_a_plan_kind_not_other():
    from types import SimpleNamespace

    from yunshu_engine.arch.plan_probes.attention import attention_kind
    from yunshu_engine.arch.plan_probes.kv import kv_kind

    module = SimpleNamespace(q_proj=object(), o_proj=object(), rope=object())
    choice = attention_kind(module, {"num_kv_shared_layers": 2}, 5)
    assert choice.kind == "kv_shared_attention" and not choice.unsupported
    assert kv_kind(choice, module, {}, 5).kind == "kv_shared"
    other = attention_kind(module, {}, 5)
    assert other.kind == "other"


def test_a_gated_mlp_with_a_gelu_activation_is_geglu_not_swiglu():
    # a gemma-style MLP (gelu gate): the SwiGLU block would compute silu and change the output
    for key in ("hidden_activation", "hidden_act"):
        got = mlp_kind(_dense(), {key: "gelu_pytorch_tanh"}, 0)
        assert got == BlockChoice("geglu_dense", split_invariant=False)
    assert mlp_kind(_dense(), {"hidden_act": "silu"}, 0).kind == "swiglu_dense"
    assert mlp_kind(_dense(), {"hidden_act": "swish"}, 0).kind == "swiglu_dense"


def test_a_config_that_names_no_activation_fails_closed_never_swiglu(
    real_activation_probe,
):
    # mlx-lm's gemma3_text args carry no hidden_activation while its MLP hard-codes a tanh GELU: the old default (SiLU) bound the
    # SwiGLU block to a GeGLU module and changed every token
    got = mlp_kind(_dense(), {}, 0)
    assert got.kind == "other" and "activation unknown" in (got.unsupported or "")


def test_text_config_fills_the_activation_from_the_checkpoint_config(
    real_activation_probe,
):
    from yunshu_engine.arch import plan_build

    lm = SimpleNamespace(
        args=SimpleNamespace(hidden_size=8)
    )  # an args class without the activation field
    assert plan_build.text_config(lm).get("hidden_activation") is None
    plan_build.register_checkpoint_config(
        {"text_config": {"hidden_activation": "gelu_pytorch_tanh"}}, lm
    )
    assert plan_build.text_config(lm)["hidden_activation"] == "gelu_pytorch_tanh"
    assert mlp_kind(_dense(), plan_build.text_config(lm), 0).kind == "geglu_dense"
    # the args class's own value wins
    lm2 = SimpleNamespace(args=SimpleNamespace(hidden_size=8, hidden_act="silu"))
    plan_build.register_checkpoint_config({"hidden_act": "gelu"}, lm2)
    assert plan_build.text_config(lm2)["hidden_act"] == "silu"


def test_a_wrapper_only_args_class_still_reads_the_checkpoint_config(
    real_activation_probe,
):
    from yunshu_engine.arch import plan_build

    lm = SimpleNamespace(args=SimpleNamespace(vocab_size=10))  # no decoder keys at all
    assert plan_build.text_config(lm) == {}
    plan_build.register_checkpoint_config(
        {"text_config": {"hidden_size": 8, "hidden_act": "silu"}}, lm
    )
    assert plan_build.text_config(lm)["hidden_act"] == "silu"


def test_a_registered_config_never_reaches_another_model_that_reuses_the_id(
    real_activation_probe,
):
    """A model that cannot be weakly referenced (a SimpleNamespace) kept its registry entry keyed by id(); once it was freed a later object got
    the same id and read a stranger's checkpoint config (full M3 run: 'assert {hidden_activation: gelu_pytorch_tanh} == {}'). The reuse is
    forged here: the entry of model A sits under B's id."""
    from yunshu_engine.arch import plan_build

    a = SimpleNamespace(args=SimpleNamespace(vocab_size=10))
    b = SimpleNamespace(args=SimpleNamespace(vocab_size=10))
    plan_build.register_checkpoint_config(
        {"hidden_activation": "gelu_pytorch_tanh", "hidden_size": 8}, a
    )
    plan_build._CHECKPOINT_CONFIGS[id(b)] = plan_build._CHECKPOINT_CONFIGS[id(a)]
    try:
        assert plan_build.text_config(b) == {}
        assert plan_build.text_config(a)["hidden_activation"] == "gelu_pytorch_tanh"
    finally:
        plan_build._CHECKPOINT_CONFIGS.pop(id(a), None)
        plan_build._CHECKPOINT_CONFIGS.pop(id(b), None)
