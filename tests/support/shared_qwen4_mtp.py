"""Shared helpers of test_qwen4_mtp.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations


def tiny_config():
    return dict(
        model_type="qwen4_exp",
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        linear_num_value_heads=2,
        linear_num_key_heads=1,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=4,
        num_experts_per_tok=2,
        shared_expert_intermediate_size=32,
        moe_intermediate_size=32,
        rms_norm_eps=1e-6,
        vocab_size=64,
        max_position_embeddings=4096,
        hc_count=2,
        hc_lowrank=8,
        ple_layer_ids=[],
        ple_embed_dim=32,
        heads_per_ngram=2,
        indexer_n_heads=2,
        indexer_head_dim=16,
        indexer_budget=8,
        indexer_compress_ratio=4,
        layer_types=["linear_attention", "qwen_sparse_attention"],
    )
