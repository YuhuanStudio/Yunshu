import ast
import pathlib

import pytest

from yunshu_engine.arch import registry
from yunshu_engine.arch.manifest import CheckpointAliases
from yunshu_engine.checkpoint_keys import (
    apply_checkpoint_aliases,
    checkpoint_aliases_for,
    checkpoint_key_remaps,
)

# -- generic applier, fake rule set (no model names) --------------------------------------------


FAKE = CheckpointAliases(rules=((r"^old\.([\w.]+)$", r"new.\1"), (r"\.w$", ".weight")))


def test_applier_runs_rules_in_order_and_keeps_values():
    out = apply_checkpoint_aliases(FAKE, {"old.a": 1, "old.b.w": 2, "other.c": 3})
    assert out == {"new.a": 1, "new.b.weight": 2, "other.c": 3}


def test_applier_is_identity_when_nothing_matches():
    weights = {"x.y": 1, "z": 2}
    assert apply_checkpoint_aliases(FAKE, weights) == weights


def test_applier_raises_on_collision():
    with pytest.raises(ValueError, match="collision"):
        apply_checkpoint_aliases(FAKE, {"old.a": 1, "new.a": 2})


def test_applier_empty_rules_is_identity():
    assert apply_checkpoint_aliases(CheckpointAliases(), {"a": 1}) == {"a": 1}


# -- GLM rules on the real layer-0 layout of the Jundot oQ2e checkpoint -------------------------

GLM_PREFIX = "language_model.model.layers.0.self_attn."
GLM_LAYER0 = [
    "forget_gate.A_log",
    "forget_gate.dt_bias",
    "forget_gate.f_a_proj.weight",
    "forget_gate.f_a_proj.scales",
    "forget_gate.f_a_proj.biases",
    "forget_gate.f_b_proj.weight",
    "forget_gate.f_b_proj.scales",
    "forget_gate.f_b_proj.biases",
    "b_proj.weight",
    "b_proj.scales",
    "b_proj.biases",
    "g_a_proj.weight",
    "g_a_proj.scales",
    "g_a_proj.biases",
    "g_b_proj.weight",
    "q_proj.weight",
    "k_proj.weight",
    "v_proj.weight",
    "o_proj.weight",
    "o_norm.weight",
    "conv1d.weight",
]


def test_glm_rules_map_checkpoint_layer0_to_upstream_names():
    weights = {GLM_PREFIX + k: f"t{i}" for i, k in enumerate(GLM_LAYER0)}
    out = checkpoint_key_remaps({"model_type": "glm5_next"}, weights)
    expected = {
        GLM_PREFIX + "A_log": "t0",
        GLM_PREFIX + "dt_bias": "t1",
        GLM_PREFIX + "f_a_proj.weight": "t2",
        GLM_PREFIX + "f_a_proj.scales": "t3",
        GLM_PREFIX + "f_a_proj.biases": "t4",
        GLM_PREFIX + "f_b_proj.weight": "t5",
        GLM_PREFIX + "f_b_proj.scales": "t6",
        GLM_PREFIX + "f_b_proj.biases": "t7",
        GLM_PREFIX + "b_proj.weight": "t8",
        GLM_PREFIX + "b_proj.scales": "t9",
        GLM_PREFIX + "b_proj.biases": "t10",
        GLM_PREFIX + "g_a_proj.weight": "t11",
        GLM_PREFIX + "g_a_proj.scales": "t12",
        GLM_PREFIX + "g_a_proj.biases": "t13",
        GLM_PREFIX + "g_b_proj.weight": "t14",
        GLM_PREFIX + "q_proj.weight": "t15",
        GLM_PREFIX + "k_proj.weight": "t16",
        GLM_PREFIX + "v_proj.weight": "t17",
        GLM_PREFIX + "o_proj.weight": "t18",
        GLM_PREFIX + "o_norm.weight": "t19",
        GLM_PREFIX + "qkv_conv.conv.weight": "t20",
    }
    assert out == expected


def test_glm_rules_are_self_retiring():
    upstream = {GLM_PREFIX + "A_log": 1, GLM_PREFIX + "qkv_conv.conv.weight": 2}
    assert checkpoint_key_remaps({"model_type": "glm5_next"}, upstream) == upstream


def test_glm_rules_only_touch_self_attn():
    ck = {"language_model.model.layers.0.mlp.forget_gate.A_log": 1}
    assert checkpoint_key_remaps({"model_type": "glm5_next"}, ck) == ck


def test_glm_aliases_are_served_by_generic_arch():
    assert registry.resolve("glm5_next") == "generic"
    assert checkpoint_aliases_for("glm5_next") is not None
    assert checkpoint_aliases_for("qwen3_5") is None


def test_dispatch_uses_text_config_and_skips_unknown_types():
    ck = {GLM_PREFIX + "forget_gate.dt_bias": 1}
    renamed = {GLM_PREFIX + "dt_bias": 1}
    assert (
        checkpoint_key_remaps({"text_config": {"model_type": "glm5_next"}}, ck)
        == renamed
    )
    assert checkpoint_key_remaps({"model_type": "qwen3_5"}, ck) is ck
    assert checkpoint_key_remaps(None, ck) is ck


# -- guard: the applier module names no model -------------------------------------------------

_SRC = (
    pathlib.Path(__file__).resolve().parents[2]
    / "python/yunshu_engine/checkpoint_keys.py"
)
_FORBIDDEN = ("glm", "qwen", "gemma", "deepseek", "flash")


def test_checkpoint_keys_has_no_model_type_literals():
    tree = ast.parse(_SRC.read_text())
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(
            node, (ast.Module, ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef)
        )
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    known = {t for e in registry.ENTRIES for t in registry.types_of(e)}
    known |= {mt for e in registry.ENTRIES for mt, _ in e.pairs}
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstrings
        ):
            low = node.value.lower()
            assert node.value not in known, f"model_type literal {node.value!r}"
            assert not any(tok in low for tok in _FORBIDDEN), (
                f"model name literal {node.value!r}"
            )


def test_glm_vision_tower_is_renamed_to_upstream_prefix():
    ck = {
        "vision_model.blocks.0.attn.qkv.weight": 1,
        "vision_model.merger.proj.weight": 2,
    }
    out = checkpoint_key_remaps({"model_type": "glm5_next"}, ck)
    assert out == {
        "vision_tower.blocks.0.attn.qkv.weight": 1,
        "vision_tower.merger.proj.weight": 2,
    }


def test_bare_backbone_checkpoint_gets_the_model_prefix():
    """m3sweep 12-05: Qwen3-Embedding-0.6B (310 bare tensors) failed the strict load ("Missing 310 parameters")
    after the text path moved to the shared loader, which dropped the old rename."""
    from yunshu_engine.checkpoint_keys import bare_backbone, checkpoint_key_remaps

    bare = {
        "embed_tokens.weight": 1,
        "layers.0.mlp.up_proj.weight": 2,
        "norm.weight": 3,
    }
    out = checkpoint_key_remaps({"model_type": "qwen3"}, dict(bare))
    assert out == {
        "model.embed_tokens.weight": 1,
        "model.layers.0.mlp.up_proj.weight": 2,
        "model.norm.weight": 3,
    }
    # an ordinary checkpoint (or one with any tensor outside the backbone) is left alone
    assert bare_backbone({"model.embed_tokens.weight": 1}) is None
    assert bare_backbone({**bare, "lm_head.weight": 4}) is None
    assert bare_backbone({}) is None
