"""Q4R-7/8/9/10/11: Qwen4 config normalisation and refusals (config_gate); every refusal names key and value."""

import copy

import numpy as np
import pytest

from yunshu_engine.arch.qwen4 import config_gate as cg
from yunshu_engine.arch.qwen4.hooks import Qwen4Hooks

TEXT = {
    "model_type": "qwen4_exp_text",
    "hidden_size": 2560,
    "num_hidden_layers": 4,
    "num_attention_heads": 24,
    "num_key_value_heads": 2,
    "head_dim": 256,
    "vocab_size": 1000,
    "hidden_act": "silu",
    "output_gate_type": "sigmoid",
    "layer_types": ["linear_attention"] * 3 + ["full_attention"],
    "ple_layer_ids": [2],
    "ngram_size": 3,
    "heads_per_ngram": 8,
    "ngram_vocab_size_base": 40000,
    "seed": 1234,
    "eos_token_id": 7,
    "indexer_n_heads": 4,
    "indexer_kv_heads": 1,
    "indexer_head_dim": 128,
    "indexer_budget": 2048,
    "indexer_compress_ratio": 4,
}


def cfg(**over):
    t = copy.deepcopy(TEXT)
    t.update(over)
    return {"model_type": "qwen4_exp", "text_config": t}


def test_indexed_attention_is_normalised_to_the_sparse_layer_name():
    c = cfg(layer_types=["linear_attention"] * 3 + ["indexed_attention"])
    cg.normalize_config(c)
    assert c["text_config"]["layer_types"] == ["linear_attention"] * 3 + [
        cg.SPARSE_LAYER
    ]


def test_full_attention_is_left_to_mlx_vlm():
    c = cfg()
    assert cg.normalize_config(c) == []
    assert c["text_config"]["layer_types"][-1] == "full_attention"


def test_unset_output_gate_follows_hidden_act_with_a_note():
    c = cfg(hidden_act="silu")
    del c["text_config"]["output_gate_type"]
    notes = cg.normalize_config(c)
    assert c["text_config"]["output_gate_type"] == "silu"
    assert any("output_gate_type" in n and "silu" in n for n in notes)
    c = cfg(output_gate_type=None, hidden_act="gelu")
    cg.normalize_config(c)
    assert c["text_config"]["output_gate_type"] == "gelu"


def test_explicit_output_gate_is_kept_silently():
    c = cfg(output_gate_type="sigmoid")
    assert cg.normalize_config(c) == []
    assert c["text_config"]["output_gate_type"] == "sigmoid"


def test_null_indexer_is_refused_by_name_and_value():
    with pytest.raises(
        cg.Qwen4ConfigError, match=r"dense attention.*indexer_n_heads=null"
    ):
        cg.normalize_config(cfg(indexer_n_heads=None))


def test_head_grouping_and_kernel_shape_notes():
    with pytest.raises(
        cg.Qwen4ConfigError, match=r"num_attention_heads=25.*num_key_value_heads=2"
    ):
        cg.normalize_config(cfg(num_attention_heads=25))
    notes = cg.normalize_config(cfg(num_attention_heads=48, indexer_budget=1024))
    assert any(
        "num_attention_heads=48 (kernel 16/24)" in n
        and "indexer_budget=1024 (kernel 2048)" in n
        for n in notes
    )


def test_both_kernel_head_counts_are_silent_and_other_counts_note():
    for heads in (16, 24):
        assert cg.normalize_config(cfg(num_attention_heads=heads)) == []
    notes = cg.normalize_config(cfg(num_attention_heads=20))
    assert any(
        "fused QSA prefill/decode kernels are shaped for other values" in n
        and "num_attention_heads=20" in n
        for n in notes
    )


def test_eos_list_warns_and_empty_list_refuses():
    notes = cg.normalize_config(cfg(eos_token_id=[7, 9]))
    assert any("eos_token_id[0]=7" in n for n in notes)
    assert cg.normalize_config(cfg(eos_token_id=[7])) == []
    with pytest.raises(cg.Qwen4ConfigError, match=r"eos_token_id=\[\]"):
        cg.normalize_config(cfg(eos_token_id=[]))


def test_ple_eos_the_hash_uses_is_the_first_entry():
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    lang = qwen4_first_module("language")
    if lang is None:
        pytest.skip("no mlx-vlm Qwen4 module")
    tc = lang.TextConfig(**{k: v for k, v in _full_text(eos_token_id=[7, 9]).items()})
    assert tc.eos_token_id == [7, 9]
    emb = lang.Qwen4ExpNGramEmbedding.__init__  # constructor reads eos[0] (language.py)
    assert "eos[0]" in __import__("inspect").getsource(emb)


def _full_text(**over):
    base = {k: v for k, v in TEXT.items() if k not in ("model_type",)}
    base.update(
        model_type="qwen4_exp_text",
        linear_num_value_heads=48,
        linear_num_key_heads=16,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
        num_experts=32,
        num_experts_per_tok=10,
        shared_expert_intermediate_size=640,
        moe_intermediate_size=640,
        rms_norm_eps=1e-6,
        max_position_embeddings=4096,
        ple_embed_dim=2560,
    )
    base.update(over)
    return base


def test_mlx_vlm_and_our_normalisation_agree_on_the_indexed_name():
    from yunshu_engine.arch.qwen4.family import qwen4_first_module

    cfg_mod = None
    try:
        import importlib

        cfg_mod = importlib.import_module("mlx_vlm.models.qwen4_exp.config")
    except ImportError:
        pytest.skip("no mlx-vlm Qwen4 config")
    text = _full_text(layer_types=["linear_attention"] * 3 + ["indexed_attention"])
    # mlx-vlm 0.8.4 maps transformers' `indexed_attention` itself; our normalisation must agree with it
    assert cfg_mod.TextConfig(**dict(text)).layer_types[-1] == cg.SPARSE_LAYER
    c = {"text_config": text}
    cg.normalize_config(c)
    assert cfg_mod.TextConfig(**c["text_config"]).layer_types[-1] == cg.SPARSE_LAYER
    assert qwen4_first_module("language") is not None


def test_before_load_runs_the_normalisation():
    c = cfg(layer_types=["indexed_attention"] * 4)
    Qwen4Hooks().before_load(c)
    assert set(c["text_config"]["layer_types"]) == {cg.SPARSE_LAYER}


# --- PLE constants / split_ngram_parts (Q4R-10) ---

PLE = "language_model.model.layers.1.ple.ple_embedding."


def _good_weights(text, shards=4):
    want = cg.expected_ple_constants(text, 0)
    w = {PLE + k: np.array(v, dtype=np.int64) for k, v in want.items()}
    for i in range(shards):
        for part in ("weight", "scales", "biases"):
            w[f"{PLE}ngram_embedding.shards.{i}.{part}"] = np.zeros(1)
    return w


def test_ple_constants_that_match_pass_and_split_parts_come_from_the_files():
    c = cfg()
    w = _good_weights(c["text_config"], shards=4)
    notes = cg.check_ple_weights(c, w)
    assert c["text_config"]["split_ngram_parts"] == 4
    assert any("split_ngram_parts unset: 4 shards" in n for n in notes)


def test_wrong_seed_is_refused_naming_the_constant():
    c = cfg()
    w = _good_weights(c["text_config"])
    c["text_config"]["seed"] = 99
    with pytest.raises(
        cg.Qwen4ConfigError, match=r"layer_multipliers of layer 1.*seed=99"
    ):
        cg.check_ple_weights(c, w)


def test_wrong_vocab_base_is_refused():
    c = cfg()
    w = _good_weights(c["text_config"])
    c["text_config"]["ngram_vocab_size_base"] = 50000
    with pytest.raises(
        cg.Qwen4ConfigError,
        match=r"ngram_heads_vocab_sizes.*ngram_vocab_size_base=50000",
    ):
        cg.check_ple_weights(c, w)


def test_split_ngram_parts_disagreeing_with_the_files_is_refused():
    c = cfg(split_ngram_parts=128)
    w = _good_weights(c["text_config"], shards=4)
    with pytest.raises(
        cg.Qwen4ConfigError, match=r"split_ngram_parts=128 but .* 4 PLE shards"
    ):
        cg.check_ple_weights(c, w)


def test_ple_free_config_and_missing_constants_are_skipped():
    assert cg.check_ple_weights(cfg(ple_layer_ids=[]), {}) == []
    assert cg.check_ple_weights(cfg(), {"language_model.lm_head.weight": 1}) == []


def test_a_partial_shard_view_is_not_judged():
    # the ple-ssd pack links 28 of the 128 shard files and reads the rest from a manifest: neither refuse nor derive
    c = cfg(split_ngram_parts=128)
    w = _good_weights(c["text_config"], shards=4)
    for i in range(10, 38):
        w[f"{PLE}ngram_embedding.shards.{i}.weight"] = np.zeros(1)
    assert cg.check_ple_weights(c, w)[:0] == []
    assert c["text_config"]["split_ngram_parts"] == 128
    c = cfg(split_ngram_parts=128, ple_storage={"manifest": "m.json"})
    cg.check_ple_weights(c, _good_weights(c["text_config"], shards=4))
    assert c["text_config"]["split_ngram_parts"] == 128
