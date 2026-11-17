"""Tiny random-weight 4-bit models for the gspec window probes (M3-sized): ``tiny:nemotron_h``."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_unflatten

VOCAB = 512


class TinyTok:
    """Byte tokenizer stand-in: encode() maps text bytes into the tiny vocabulary."""

    def encode(self, text):
        return [(b * 7 + 3) % VOCAB for b in text.encode()]


def nemotron_h(pattern="M*EM-EM*E"):
    from mlx_vlm.models.nemotron_h.config import ModelConfig
    from mlx_vlm.models.nemotron_h.nemotron_h import Model

    cfg = ModelConfig.from_dict(
        dict(
            model_type="nemotron_h",
            vocab_size=VOCAB,
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=len(pattern),
            max_position_embeddings=2048,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=64,
            attention_bias=False,
            mamba_num_heads=8,
            mamba_head_dim=32,
            mamba_proj_bias=False,
            ssm_state_size=128,
            conv_kernel=4,
            n_groups=2,
            mlp_bias=False,
            layer_norm_epsilon=1e-5,
            use_bias=False,
            use_conv_bias=True,
            hybrid_override_pattern=list(pattern),
            moe_intermediate_size=128,
            moe_shared_expert_intermediate_size=128,
            moe_latent_size=64,
            n_group=2,
            n_routed_experts=8,
            n_shared_experts=1,
            topk_group=1,
            num_experts_per_tok=3,
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
    )
    return Model(cfg)


def build(name):
    """(language_model, tokenizer, "tiny"): random bf16 weights, then 4-bit group-64 quantised."""
    if name != "nemotron_h":
        raise ValueError(f"no tiny model {name}")
    mx.random.seed(11)
    model = nemotron_h()
    rnd = []
    for k, v in tree_flatten(model.parameters()):
        if "A_log" in k:
            rnd.append((k, mx.log(mx.random.uniform(1, 8, v.shape))))
        elif "dt_bias" in k or "e_score_correction_bias" in k:
            rnd.append((k, mx.random.normal(v.shape) * 0.5))
        elif k.endswith(".D"):
            rnd.append((k, mx.random.normal(v.shape)))
        elif v.ndim >= 2:
            rnd.append((k, (mx.random.normal(v.shape) * 0.06).astype(mx.bfloat16)))
        elif "norm" in k:
            rnd.append((k, (1 + mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16)))
        else:
            rnd.append((k, (mx.random.normal(v.shape) * 0.1).astype(mx.bfloat16)))
    model.update(tree_unflatten(rnd))
    nn.quantize(
        model,
        group_size=64,
        bits=4,
        class_predicate=lambda p, m: (
            hasattr(m, "to_quantized") and m.weight.shape[-1] % 64 == 0
        ),
    )
    mx.eval(model.parameters())
    return model.language_model, TinyTok(), "tiny"
