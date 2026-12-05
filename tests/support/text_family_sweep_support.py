"""A tiny random checkpoint for every text-library model type (the generator of the text-family sweep).

For each ``mlx_lm.models.<type>``: a config from the ModelArgs fields (``tiny_config``), a random model built from it, saved as a bf16
safetensors checkpoint. ``test_text_family_sweep.py`` loads the same directory through the text library and through the engine's own
loader (mlx-vlm text classes) and compares the logits. A type whose ModelArgs this generator cannot fill is ``unconstructible``: counted
untested, never passed."""

from __future__ import annotations

import dataclasses
import importlib
import json
from pathlib import Path
from typing import Any

HELPERS = frozenset(
    {
        "activations",
        "base",
        "bitlinear_layers",
        "cache",
        "gated_delta",
        "mla",
        "pipeline",
        "rope_utils",
        "ssm",
        "switch_layers",
    }
)

_NAMED: dict[str, Any] = dict(
    hidden_size=64, num_hidden_layers=2, intermediate_size=128, num_attention_heads=4, num_key_value_heads=2,
    vocab_size=256, rms_norm_eps=1e-6, head_dim=16, max_position_embeddings=512, rope_theta=10000.0,
    tie_word_embeddings=True, layer_norm_eps=1e-5, norm_eps=1e-6, rope_traditional=False, attention_bias=False,
    mlp_bias=False, hidden_act="silu", rope_scaling=None, moe_intermediate_size=32, num_experts=4, num_local_experts=4,
    n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, first_k_dense_replace=0, norm_topk_prob=True,
    n_group=1, topk_group=1, topk_method="noaux_tc", scoring_func="sigmoid", routed_scaling_factor=1.0,
    kv_lora_rank=32, q_lora_rank=32, qk_rope_head_dim=8, qk_nope_head_dim=16, v_head_dim=16, moe_layer_freq=1,
    mlp_only_layers=[], decoder_sparse_step=1, shared_expert_intermediate_size=32, partial_rotary_factor=1.0,
    sliding_window=64, rope_local_base_freq=10000.0, query_pre_attn_scalar=16, layer_types=None,
    intermediate_size_mlp=128, d_model=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_hidden_size=128,
)  # fmt: skip
_ALWAYS = frozenset(
    {
        "hidden_size", "num_hidden_layers", "vocab_size", "head_dim", "num_attention_heads", "num_key_value_heads",
        "intermediate_size", "moe_intermediate_size", "num_experts", "num_local_experts", "n_routed_experts",
        "max_position_embeddings", "kv_lora_rank", "q_lora_rank", "qk_rope_head_dim", "qk_nope_head_dim", "v_head_dim",
        "sliding_window", "d_model", "n_layers", "n_heads", "n_kv_heads", "ffn_hidden_size",
    }
)  # fmt: skip


# per-type values the shared names cannot give (a required key the ModelArgs defaults to None)
# a superset text config: from_dict keeps the fields a text ModelArgs declares and drops the rest
_TXT = {
    "hidden_size": 64, "num_hidden_layers": 2, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2,
    "head_dim": 16, "vocab_size": 256, "rms_norm_eps": 1e-6, "max_position_embeddings": 512, "rope_theta": 10000.0,
    "tie_word_embeddings": True, "sliding_window": 64, "rope_local_base_freq": 10000.0,
    "linear_num_value_heads": 2, "linear_num_key_heads": 2, "linear_key_head_dim": 16, "linear_value_head_dim": 16,
    "linear_conv_kernel_dim": 4, "full_attention_interval": 2, "partial_rotary_factor": 1.0, "num_experts": 4,
    "num_experts_per_tok": 2, "decoder_sparse_step": 1, "shared_expert_intermediate_size": 32, "moe_intermediate_size": 32,
    "mlp_only_layers": [], "layer_norm_eps": 1e-5, "norm_eps": 1e-6,
}  # fmt: skip
_DSV3 = {  # the deepseek_v3 ModelArgs (kimi_k25 wraps it)
    "moe_intermediate_size": 32, "n_routed_experts": 4, "n_shared_experts": 1, "num_experts_per_tok": 2,
    "first_k_dense_replace": 0, "n_group": 1, "topk_group": 1, "kv_lora_rank": 32, "q_lora_rank": 32, "qk_rope_head_dim": 8,
    "qk_nope_head_dim": 16, "v_head_dim": 16, "routed_scaling_factor": 1.0, "topk_method": "noaux_tc",
    "scoring_func": "sigmoid", "norm_topk_prob": True, "moe_layer_freq": 1,
}  # fmt: skip
_OVERRIDES: dict[str, dict[str, Any]] = {
    "qwen3": {"rope_theta": 1000000.0},
    "afm7": {"num_heads": 4, "num_kv_heads": 2, "num_kv_reuse_layers": 0},
    "afmoe": {"layer_types": ["full_attention", "sliding_attention"]},
    "baichuan_m1": {"sliding_window_layers": [0], "conv_window": 2},
    "bailing_moe_v3": {
        "n_group": 1,
        "topk_group": 1,
        "n_routed_experts": 4,
        "num_experts": 4,
        "num_experts_per_tok": 2,
    },
    "cohere2": {**_TXT, "sliding_window_pattern": 2},
    "nemotron-nas": {
        "block_configs": [
            {"attention": {"n_heads_in_group": 2}, "ffn": {"ffn_mult": 2.0}}
        ]
        * 2
    },
    "bailing_moe_linear": {"layer_group_size": 2, "group_norm_size": 2},
    "dbrx": {
        "ffn_config": {
            "moe_num_experts": 4,
            "moe_top_k": 2,
            "ffn_hidden_size": 128,
            "moe_normalize_expert_weights": 1.0,
        },
        "attn_config": {"kv_n_heads": 2, "rope_theta": 10000.0, "clip_qkv": 8.0},
    },
    "deepseek": {
        "n_shared_experts": 1,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
    },
    "deepseek_v2": {**_DSV3, "rope_scaling": {"type": "linear", "factor": 1.0}},
    "deepseek_v41": {
        **_DSV3,
        "scoring_func": "sqrtsoftplus",
        "index_topk": 2,
        "index_head_dim": 16,
        "index_n_heads": 2,
    },
    "exaone4": {
        "sliding_window_pattern": "LLLG",
        "rope_scaling": None,
        "num_hidden_layers": 4,
    },
    "exaone_moe": {
        "layer_types": ["full_attention", "sliding_attention"],
        "is_moe_layer": [False, True],
    },
    "gemma3": {
        "text_config": {
            **_TXT,
            "model_type": "gemma3_text",
            "query_pre_attn_scalar": 16,
            "sliding_window_pattern": 2,
        }
    },
    "gemma3_text": {"sliding_window_pattern": 2},
    "gemma4_text": {"num_kv_shared_layers": 0},
    "glm_moe_dsa": {
        "index_topk": 2,
        "index_head_dim": 16,
        "index_n_heads": 2,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
    },
    "gpt_neox": {"rotary_pct": 0.5, "rotary_emb_base": 10000},
    "granitemoehybrid": {
        "rope_theta": 10000.0,
        "layer_types": ["attention", "mamba"],
        "mamba_n_heads": 4,
        "mamba_d_head": 16,
        "mamba_d_state": 16,
        "mamba_d_conv": 4,
        "mamba_n_groups": 1,
        "mamba_conv_bias": False,
        "mamba_proj_bias": False,
        "shared_intermediate_size": 128,
        "num_local_experts": 4,
        "num_experts_per_tok": 2,
    },
    "hunyuan": {
        "moe_topk": 2,
        "moe_intermediate_size": 32,
        "cla_share_factor": 2,
        "rope_scaling": {"type": "dynamic", "factor": 1.0, "alpha": 1.0},
    },
    "jamba": {"layers_block_type": ["mamba", "attention"]},
    "kimi_k25": {"text_config": {**_DSV3, **_TXT, "model_type": "deepseek_v3"}},
    "kimi_k3": {
        "text_config": {
            **_DSV3,
            **_TXT,
            "hidden_act": "situ",
            "moe_router_activation_func": "sigmoid",
            "top_k": 2,
            "moe_top_k": 2,
            "num_experts_per_token": 2,
            "linear_attn_config": {
                "kda_layers": [1],
                "num_heads": 4,
                "head_dim": 16,
                "short_conv_kernel_size": 4,
            },
        }
    },  # fmt: skip
    "kimi_linear": {
        "linear_attn_config": {
            "kda_layers": [1],
            "num_heads": 4,
            "head_dim": 16,
            "short_conv_kernel_size": 4,
        },
        "model_max_length": 512,
    },
    "kimi_vl": {"text_config": {**_DSV3, **_TXT}},
    "laguna": {
        "num_experts_per_tok": 2,
        "num_experts": 4,
        "shared_expert_intermediate_size": 32,
    },
    "lfm2": {"layer_types": ["conv", "full_attention"]},
    "lfm2-vl": {
        "text_config": {
            **_TXT,
            "model_type": "lfm2",
            "conv_bias": False,
            "conv_L_cache": 3,
            "block_dim": 64,
            "block_multiple_of": 16,
            "block_ffn_dim_multiplier": 1.0,
            "block_auto_adjust_ff_dim": False,
            "layer_types": ["conv", "full_attention"],
        }
    },  # fmt: skip
    "lfm2_moe": {
        "layer_types": ["conv", "full_attention"],
        "num_dense_layers": 1,
        "use_expert_bias": False,
        "conv_bias": False,
        "conv_L_cache": 3,
        "norm_eps": 1e-5,
    },  # fmt: skip
    "lille-130m": {
        "block_size": 512,
        "n_embd": 64,
        "n_head": 4,
        "n_layer": 2,
        "n_kv_heads": 2,
        "rope_theta": 10000.0,
    },
    "llama4": {
        "text_config": {
            **_TXT,
            "model_type": "llama4_text",
            "num_hidden_layers": 4,
            "intermediate_size_mlp": 128,
            "no_rope_layers": [1, 0, 1, 0],
            "use_qk_norm": False,
            "attention_bias": False,
            "attention_chunk_size": 8,
            "interleave_moe_layer_step": 1,
            "num_local_experts": 4,
            "num_experts_per_tok": 1,
            "rope_scaling": None,
        }
    },  # fmt: skip
    "llama4_text": {
        "no_rope_layers": [1, 1],
        "intermediate_size_mlp": 128,
        "use_qk_norm": False,
    },
    "longcat_flash": {
        "mla_scale_q_lora": True,
        "mla_scale_kv_lora": True,
        "zero_expert_type": "identity",
    },
    "longcat_flash_ngram": {"mla_scale_q_lora": True, "mla_scale_kv_lora": True},
    "rwkv7": {"head_dim": 32},
    "gemma3n": {
        "text_config": {
            **_TXT,
            "model_type": "gemma3n_text",
            "num_kv_shared_layers": 0,
            "vocab_size_per_layer_input": 256,
            "rope_local_base_freq": 10000.0,
            "final_logit_softcapping": 30.0,
            "layer_types": ["sliding_attention", "full_attention"],
            "activation_sparsity_pattern": [0.0, 0.0],
            "hidden_size_per_layer_input": 16,
            "altup_num_inputs": 2,
            "altup_coef_clip": 120.0,
            "altup_correct_scale": True,
            "altup_active_idx": 0,
            "laurel_rank": 8,
        }
    },  # fmt: skip
    "muse_spark": {
        "text_config": {
            **_TXT,
            "post_norm_eps": 1e-6,
            "layer_rope_theta": [10000.0, 10000.0],
            "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
            "layer_types": ["full_attention", "sliding_attention"],
            "final_logit_softcapping": 30.0,
            "output_multiplier": 1.0,
            "moe_hidden_size": 32,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
        }
    },  # fmt: skip
    "mamba2": {"num_heads": 8, "time_step_limit": [0.0, 100.0]},
    "mellum": {
        "layer_types": ["full_attention", "sliding_attention"],
        "rope_parameters": {
            t: {"rope_theta": 10000.0, "rope_type": "default"}
            for t in ("full_attention", "sliding_attention")
        },
    },
    "mimo_v2_flash": {"hybrid_layer_pattern": [0, 1], "moe_layer_freq": [0, 1]},
    "minicpm3": {
        "rope_scaling": {"type": "linear", "factor": 1.0},
        "dim_model_base": 64,
    },
    "minimax": {"rotary_dim": 8},
    "minimax_m3_vl": {
        "text_config": {
            **_TXT,
            "rotary_dim": 8,
            "shared_intermediate_size": 128,
            "num_local_experts": 4,
            "num_experts_per_tok": 2,
        }
    },
    "ministral3": {
        "rope_parameters": {
            "type": "default",
            "rope_type": "default",
            "rope_theta": 10000.0,
            "llama_4_scaling_beta": 0.1,
            "original_max_position_embeddings": 512,
        }
    },
    "mistral3": {
        "text_config": {
            **_TXT,
            "model_type": "ministral3",
            "rope_parameters": {
                "type": "default",
                "rope_type": "default",
                "rope_theta": 10000.0,
                "llama_4_scaling_beta": 0.1,
                "original_max_position_embeddings": 512,
            },
        }
    },  # fmt: skip
    "nemotron_h": {
        "hybrid_override_pattern": ["M", "*"],
        "mamba_num_heads": 4,
        "mamba_head_dim": 16,
    },
    "olmo3": {"layer_types": ["sliding_attention", "full_attention"]},
    "openelm": {
        "num_query_heads": [4, 4],
        "num_kv_heads": [2, 2],
        "ffn_multipliers": [1.0, 2.0],
        "ffn_dim_divisor": 8,
        "num_transformer_layers": 2,
        "model_dim": 64,
        "head_dim": 16,
    },  # fmt: skip
    "pixtral": {"text_config": {**_TXT, "model_type": "llama"}},
    "plamo": {"n_shared_head": 2},
    "mistral4": {
        "rope_parameters": {
            "rope_theta": 10000.0,
            "rope_type": "default",
            "llama_4_scaling_beta": 0.1,
            "original_max_position_embeddings": 512,
        }
    },
    "qwen": {
        "kv_channels": 16,
        "num_attention_heads": 4,
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "intermediate_size": 128,
        "vocab_size": 256,
    },  # fmt: skip
    "qwen2_vl": {"text_config": {**_TXT, "model_type": "qwen2"}},
    "qwen3_5": {"text_config": {**_TXT}},
    "qwen3_5_moe": {"text_config": {**_TXT}},
    "qwen3_vl": {"text_config": {**_TXT, "model_type": "qwen3_vl_text"}},
    "qwen3_vl_moe": {
        "text_config": {
            **_TXT,
            "model_type": "qwen3_vl_moe_text",
            "norm_topk_prob": True,
        }
    },
    "qwen3_next": {"mlp_only_layers": [], "full_attention_interval": 2},
    "recurrent_gemma": {"block_types": ["recurrent", "attention"]},
    "spark2_5": {
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {"rope_type": "default", "rope_theta": 10000.0},
        },
        "layer_types": ["sliding_attention", "full_attention"],
    },  # fmt: skip
}


def model_types() -> list[str]:
    """Every model file of the installed text library."""
    root = Path(importlib.import_module("mlx_lm").__file__ or "").parent / "models"
    names = sorted(p.stem for p in root.glob("*.py") if not p.name.startswith("_"))
    return [n for n in names if n not in HELPERS]


def tiny_config(args_class: Any, model_type: str) -> dict:
    """A small config for ``args_class`` (its ModelArgs): shared names get the tiny values, other required fields a typed default."""
    cfg: dict[str, Any] = {"model_type": model_type}
    for f in dataclasses.fields(args_class):
        if f.name == "model_type":
            continue
        required = (
            f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        )
        if f.name in _NAMED and (required or f.name in _ALWAYS):
            cfg[f.name] = _NAMED[f.name]
        elif required:
            ann = str(f.type)
            if "int" in ann and "Optional" not in ann:
                big = any(s in f.name for s in ("size", "dim"))
                many = any(s in f.name for s in ("expert", "group", "topk", "per_tok"))
                cfg[f.name] = 4 if many else (64 if big else 2)
            elif "float" in ann:
                cfg[f.name] = 1e-5
            elif "bool" in ann:
                cfg[f.name] = False
            elif "str" in ann:
                cfg[f.name] = "silu"
            else:
                cfg[f.name] = None
    cfg.update(_OVERRIDES.get(model_type, {}))
    return cfg


def write_tiny(model_type: str, out: Path) -> str | None:
    """Write the tiny checkpoint of ``model_type`` into ``out``; None when written, else why this type is unconstructible."""
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map

    try:
        arch = importlib.import_module(f"mlx_lm.models.{model_type}")
        cfg = tiny_config(arch.ModelArgs, model_type)
        model = arch.Model(arch.ModelArgs.from_dict(cfg))
        mx.random.seed(0)
        model.update(
            tree_map(
                lambda p: (
                    (mx.random.normal(p.shape) * 0.05).astype(p.dtype)
                    if (mx.issubdtype(p.dtype, mx.floating) and p.ndim >= 2)
                    else p
                ),
                model.parameters(),
            )
        )
        mx.eval(model(mx.array([[1, 2, 3, 4]])))
    except Exception as exc:  # noqa: BLE001 - any failure to build the tiny model is the verdict
        return repr(exc)[:200]
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg))
    weights = {
        k: v.astype(mx.bfloat16) if mx.issubdtype(v.dtype, mx.floating) else v
        for k, v in tree_flatten(model.parameters())
    }
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    return None


def judge(model_type: str, out: Path) -> dict:
    """One type's verdict, in this process: build the tiny checkpoint, load it with the engine's loader, compare logits.

    ``status``: untested (the generator cannot build it), refused, load_failed, loads (no comparison) or bitwise / diff."""
    import mlx.core as mx

    why = write_tiny(model_type, out)
    if why is not None:
        return {"status": "untested", "msg": why}
    from yunshu_engine.arch import registry
    from yunshu_engine.engine import Engine
    from yunshu_engine.kernels import scope

    config = json.loads((out / "config.json").read_text())
    eng = Engine(str(out))
    eng._estream_resident = 0.0
    eng._text_only = True
    eng._has_vision = False
    ids = mx.array([list(range(1, 33))])
    try:
        with scope.family_scope(registry.load_hooks(config).family):
            model = eng._load_vision_model(out)
        got = model.language_model(ids)
        # a tied llama4_text head returns the bare array (mlx-vlm)
        got = getattr(got, "logits", got)
        mx.eval(got)
    except Exception as exc:  # noqa: BLE001 - the verdict of one type
        if isinstance(exc, RuntimeError) and (
            "implemented only in mlx-lm" in str(exc)
            or "ships only a language module" in str(exc)
        ):
            return {"status": "refused", "msg": str(exc)[:200]}
        return {"status": "load_failed", "msg": repr(exc)[:300]}
    from mlx_lm.utils import load_model

    try:
        ref_model, _ = load_model(out, lazy=False)
        ref = ref_model(ids)
        mx.eval(ref)
    except Exception as exc:  # noqa: BLE001
        return {
            "status": "loads",
            "msg": f"the text library cannot load its own tiny checkpoint: {exc!r}"[
                :200
            ],
        }
    same = mx.array_equal(got.astype(mx.float32), ref.astype(mx.float32)).item()
    return {"status": "bitwise" if same else "diff"}


# python -m tests.support.text_family_sweep_support TYPE DIR: one JSON line (a crash has none)
if __name__ == "__main__":
    import sys

    print("VERDICT " + json.dumps(judge(sys.argv[1], Path(sys.argv[2]))))
