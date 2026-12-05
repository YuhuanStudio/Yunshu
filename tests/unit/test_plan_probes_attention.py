"""Attention probe table (MODM DESIGN section 2): structure per layer index -> BlockChoice."""

import ast
import inspect
from types import SimpleNamespace

import pytest

from yunshu_engine.arch import plan_probes
from yunshu_engine.arch.plan import BlockChoice
from yunshu_engine.arch.plan_probes import attention
from yunshu_engine.arch.plan_probes.attention import attention_kind


def plain_attn(**extra):
    base = {"q_proj": 1, "k_proj": 1, "v_proj": 1, "o_proj": 1, "rope": 1}
    base.update(extra)
    return SimpleNamespace(**base)


def test_plan_probes_package_is_importable():
    assert plan_probes.__name__ == "yunshu_engine.arch.plan_probes"


def test_plain_gqa():
    got = attention_kind(plain_attn(), {}, 0)
    assert got == BlockChoice("plain_gqa", split_invariant=False, unsupported="")


def test_qk_norm_gqa():
    got = attention_kind(plain_attn(q_norm=1, k_norm=1), {}, 0)
    assert got.kind == "qk_norm_gqa"
    assert got.unsupported == ""
    assert got.split_invariant is False


def test_mla_attention_from_kv_lora_rank():
    got = attention_kind(plain_attn(), {"kv_lora_rank": 512, "q_lora_rank": 1536}, 0)
    assert got == BlockChoice("mla_attention", split_invariant=False, unsupported="")


def test_mla_with_indexer_stays_mla_and_usable():
    cfg = {"kv_lora_rank": 512, "index_topk": 2048}
    assert attention_kind(plain_attn(), cfg, 0).kind == "mla_attention"
    assert (
        attention_kind(plain_attn(indexer=1), {"kv_lora_rank": 512}, 0).unsupported
        == ""
    )


def test_gated_delta_from_layer_types():
    cfg = {"layer_types": ["linear_attention", "full_attention"]}
    got = attention_kind(None, cfg, 0)
    assert got.kind == "gated_delta"
    assert got.unsupported == ""


def test_gated_delta_from_module_attributes():
    module = plain_attn(conv1d=1, A_log=1)
    assert attention_kind(module, {}, 3).kind == "gated_delta"


def test_sliding_window_from_layer_types():
    cfg = {"layer_types": ["full_attention", "sliding_attention"]}
    assert attention_kind(plain_attn(), cfg, 1).kind == "sliding_window_attention"


def test_sliding_window_from_config_without_layer_types():
    assert (
        attention_kind(plain_attn(), {"sliding_window": 512}, 0).kind
        == "sliding_window_attention"
    )


def test_sliding_window_from_module_window_size():
    assert (
        attention_kind(plain_attn(window_size=128), {}, 0).kind
        == "sliding_window_attention"
    )


def test_mla_beats_sliding_window():
    cfg = {"kv_lora_rank": 512, "sliding_window": 512}
    assert attention_kind(plain_attn(window_size=128), cfg, 0).kind == "mla_attention"


def test_layer_types_index_out_of_range_does_not_raise():
    cfg = {"layer_types": ["full_attention"]}
    got = attention_kind(plain_attn(), cfg, 5)
    assert got == BlockChoice("plain_gqa", split_invariant=False, unsupported="")


def test_missing_attributes_name_them_in_order():
    module = SimpleNamespace(q_proj=1, o_proj=1)
    got = attention_kind(module, {}, 0)
    assert got.kind == "other"
    assert got.unsupported == "attention lacks k_proj, v_proj, rope"


def test_no_attention_module_reason():
    got = attention_kind(None, {}, 0)
    assert got == BlockChoice(
        "other", split_invariant=False, unsupported="no attention module"
    )


def test_sinks_are_other_with_reason():
    got = attention_kind(plain_attn(sinks=1), {}, 0)
    assert got == BlockChoice(
        "other", split_invariant=False, unsupported="attention has sinks"
    )


@pytest.mark.parametrize("model_type", ["qwen3", "gemma4", "glm5"])
def test_model_type_alone_never_selects_a_family_kind(model_type):
    cfg = {"model_type": model_type}
    assert attention_kind(plain_attn(), cfg, 0).kind == "plain_gqa"
    got = attention_kind(None, cfg, 0)
    assert got.kind == "other"
    assert got.unsupported == "no attention module"


def test_probe_source_does_not_read_model_type_or_module_name():
    # source-scan: structure guard, the plan probe must never dispatch on model_type or a module name (absence in source)
    source = inspect.getsource(attention)
    tree = ast.parse(source)
    strings = {
        n.value
        for n in ast.walk(tree)
        if isinstance(n, ast.Constant) and isinstance(n.value, str)
    }
    assert "model_type" not in strings
    assert "model_type" not in source
    assert "__name__ ==" not in source


def test_rotary_emb_counts_as_the_rope_module():
    # mlx_vlm Qwen3_5Attention (the 27B): q/k/v/o_proj, q_norm, k_norm and ``rotary_emb`` (no ``rope``)
    qwen35 = SimpleNamespace(
        q_proj=1, k_proj=1, v_proj=1, o_proj=1, q_norm=1, k_norm=1, rotary_emb=1
    )
    got = attention_kind(qwen35, {"layer_types": ["full_attention"]}, 0)
    assert got.kind == "qk_norm_gqa" and not got.unsupported


def test_a_module_with_neither_rope_name_is_the_no_rope_stage():
    # a layer without rope (global layers of some families, NoPE layers) is the staged block's no-rope stage; the bind self-check decides
    bare = SimpleNamespace(q_proj=1, k_proj=1, v_proj=1, o_proj=1)
    got = attention_kind(bare, {}, 0)
    assert got.kind == "staged_gqa" and not got.unsupported
    assert (
        "rope" in attention_kind(SimpleNamespace(q_proj=1, o_proj=1), {}, 0).unsupported
    )


def _gated_qwen35(**extra):
    # mlx_vlm Qwen3_5Attention: q_proj emits query and gate (2 * heads * head_dim rows)
    weight = SimpleNamespace(shape=(2 * 8 * 64, 512))
    return SimpleNamespace(
        q_proj=SimpleNamespace(weight=weight),
        k_proj=1,
        v_proj=1,
        o_proj=1,
        q_norm=1,
        k_norm=1,
        rotary_emb=1,
        num_attention_heads=8,
        head_dim=64,
        **extra,
    )


def test_a_gated_query_projection_is_its_own_kind():
    got = attention_kind(_gated_qwen35(), {"layer_types": ["full_attention"]}, 0)
    assert got.kind == "gated_qk_norm_gqa" and not got.unsupported


def test_a_plain_qk_norm_module_is_not_gated():
    plain = _gated_qwen35()
    plain.q_proj.weight.shape = (8 * 64, 512)
    assert attention_kind(plain, {}, 0).kind == "qk_norm_gqa"
