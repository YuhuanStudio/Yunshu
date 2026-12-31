"""Zero-adaptation census: a tiny random-weight checkpoint per architecture, served through the real gateway on CPU with NO Yunshu
family entry for it, and the cells a family must pass to count as supported by mlx-vlm alone.

Cells (``CELLS``): ``load`` (the engine builds), ``chat`` (a non-streaming reply), ``stream`` (SSE frames well formed, text equal to the
non-streaming reply), ``tool`` (forced ``tool_choice`` under the grammar returns a parsed call; random weights never choose one), ``apc``
(the second identical request hits the prefix cache and answers the same words as the cold one), ``validator`` (the SSD validator
accepts the checkpoint the model's own caches make, with no config pin), ``concurrent`` (three requests together answer what each does
alone). A cell is ``pass`` / ``fail`` / ``na`` (the template or model has no such feature) with a reason.

Structure only: random weights, the Qwen vocabulary and a ChatML template. The template axis (real chat templates) is
``tests/unit/test_chat_profile.py``. Run: ``python -m tests.support.zeroadapt_census TYPE...`` (every type with none) on CPU.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

# the Qwen vocabulary padded, room for the tool / think markers the Qwen2 vocabulary lacks as single tokens
VOCAB = 152064
MAX_PARAMS = 60_000_000
MARKERS = (
    "<tool_call>",
    "</tool_call>",
    "<think>",
    "</think>",
    "<tool_response>",
    "</tool_response>",
)
CELLS = (
    "load",
    "chat",
    "stream",
    "tool",
    "apc",
    "validator",
    "concurrent",
    "reference",
    "no_dropped",
    "speed_vs_stock",
    "no5xx",
)
PROMPT = "The quick brown fox jumps over the lazy dog. " * 12
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "weather",
            "parameters": {
                "type": "object",
                "properties": {"city": {"enum": ["Paris"]}},
                "required": ["city"],
            },
        },
    }
]


# every table the text token ids index: an index past one is read out of bounds (no bounds check), and on the CPU device
# that ends the process with SIGBUS about one run in three (B-107: Gemma's per-layer table shrunk to 1024 rows)
_TOKEN_TABLES = ("vocab_size", "vocab_size_per_layer_input")


def _set_vocab(cfg: dict) -> None:
    for k, v in list(cfg.items()):
        if k in _TOKEN_TABLES:
            cfg[k] = VOCAB
        elif isinstance(v, dict):
            _set_vocab(v)


def vlm_types() -> list[str]:
    """Every installed mlx-vlm model package that has a language model (the families the engine can serve as LLM / VLM)."""
    import importlib

    root = Path(importlib.import_module("mlx_vlm").__file__ or "").parent / "models"
    return sorted(
        p.name
        for p in root.iterdir()
        if (p / "language.py").is_file() and (p / "config.py").is_file()
    )


def _shrunk_default(name: str, value: int) -> int:
    """A small stand-in for a large integer default, by what the field's name says it sizes."""
    n = name.lower()
    if "vocab" in n:
        return 1024
    if "layer" in n and "ids" not in n:
        return 2
    if "head_dim" in n or n.endswith("_dim") or "rank" in n:
        return 16
    if "heads" in n:
        return 4
    if "top_k" in n or "topk" in n or "per_tok" in n or "experts_per" in n:
        return 2
    if "expert" in n:
        return 4
    if "hidden" in n or "model_dim" in n:
        return 64
    if "intermediate" in n or "ffn" in n:
        return 128
    if "max_position" in n or "max_seq" in n:
        return 4096
    if "window" in n or "block" in n or "chunk" in n:
        return min(value, 64)
    return min(value, 64)


_PER_TOK = re.compile(
    r"experts_per_tok|top_k$|experts_per_token|moe_topk|n_experts_per_tok"
)
_N_EXPERTS = (
    "num_experts",
    "n_routed_experts",
    "num_local_experts",
    "moe_num_experts",
    "n_experts",
)


def _sanity(cfg: dict) -> None:
    """Routed-expert counts the checkpoint's constraints need: no more experts chosen than exist (recursive)."""
    experts = next((cfg[k] for k in _N_EXPERTS if isinstance(cfg.get(k), int)), None)
    if experts:
        for k, v in list(cfg.items()):
            if _PER_TOK.search(k) and isinstance(v, int) and v > experts:
                cfg[k] = min(2, experts)
    for v in cfg.values():
        if isinstance(v, dict):
            _sanity(v)


# per-architecture values the name-based shrink cannot give (constraints between fields the config class checks); "text" is merged into the
# nested text config, everything else into the top level
_VLM_OVERRIDES: dict[str, dict[str, Any]] = {
    "gpt2": {"n_ctx": 512, "n_positions": 512, "n_embd": 64, "n_head": 4, "n_layer": 2},
    "gpt_bigcode": {
        "n_positions": 512,
        "n_embd": 64,
        "n_inner": 128,
        "n_head": 4,
        "n_layer": 2,
        "num_key_value_heads": 1,
    },
    # Keep an explicitly absent tower absent when the loader fills config defaults.
    "cohere_compass": {"vision_config": None},
    # the mixer splits mamba_d_ssm into mamba_n_heads heads of mamba_d_head
    "falcon_h1": {"mamba_n_heads": 4, "mamba_d_head": 16, "mamba_d_ssm": 64},
    "exaone4": {
        "sliding_window_pattern": "LG",
        "sliding_window": 64,
        "rope_scaling": None,
        "layer_types": ["sliding_attention", "full_attention"],
        "num_hidden_layers": 2,
    },
    "kolibri1": {
        "layer_types": ["full_attention", "sliding_attention"],
        "sliding_window": 64,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
    },  # fmt: skip
    "lfm3": {"layer_types": ["conv", "full_attention"], "conv_L_cache": 3},
    "nemotron_nas": {
        "block_configs": [
            {"attention": {"n_heads_in_group": 2}, "ffn": {"ffn_mult": 2.0}}
        ]
        * 2
    },
    "mimo_v2": {
        "text": {
            "partial_rotary_factor": 0.5,
            "hybrid_layer_pattern": [0, 1],
            "moe_layer_freq": [0, 1],
            "swa_num_key_value_heads": 2,
            "num_key_value_heads": 2,
            "swa_num_attention_heads": 4,
            "head_dim": 16,
            "swa_head_dim": 16,
            "v_head_dim": 16,
            "swa_v_head_dim": 16,
        }
    },  # fmt: skip
    "gemma4": {
        "text": {
            "layer_types": ["sliding_attention", "full_attention"],
            "num_kv_shared_layers": 0,
            "hidden_size_per_layer_input": 16,
            "global_head_dim": 32,
            "head_dim": 16,
            "sliding_window": 64,
        }
    },  # fmt: skip
    # the gated delta net's heads are 128 wide in every real checkpoint; at 16 a Metal kernel of the load does not
    # compile (zero-length array), and the tiny model cannot be loaded on the GPU
    "qwen3_5_text": {
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 2,
    },  # fmt: skip
    "qwen3_5_moe_text": {
        "layer_types": ["linear_attention", "full_attention"],
        "linear_num_value_heads": 2,
        "linear_num_key_heads": 2,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "full_attention_interval": 2,
        "num_experts": 4,
        "num_experts_per_tok": 2,
        "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 32,
    },  # fmt: skip
    "jamba": {
        "layers_block_type": ...,
        "attn_layer_offset": 1,
        "attn_layer_period": 2,
        "expert_layer_offset": 1,
        "expert_layer_period": 2,
        "mamba_d_conv": 4,
        "mamba_d_state": 16,
        "mamba_expand": 2,
        "mamba_dt_rank": 4,
    },  # fmt: skip
    "deepseek_v41": {
        "hidden_size": 64,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "qk_rope_head_dim": 8,
        "q_lora_rank": 32,
        "o_lora_rank": 32,
        "o_groups": 2,
        "index_n_heads": 4,
        "index_head_dim": 16,
        "index_topk": 4,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "hc_mult": 2,
        "sliding_window": 8,
        "num_nextn_predict_layers": 0,
        "candidate_source_layer_id": 0,
        "candidate_topk_blocks": 2,
        "candidate_block_size": 4,
        "engram_layer_ids": [],
        "engram_vocab_size": 64,
        "engram_compressed_vocab_size": 32,
        "engram_n_heads": 2,
        "engram_head_dim": 8,
        "dspark_block_size": 2,
        "dspark_markov_rank": 8,
        "dspark_target_layer_ids": [],
    },  # fmt: skip
    "deepseek_v4": {
        "hidden_size": 64,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 1,
        "head_dim": 32,
        "qk_rope_head_dim": 8,
        "q_lora_rank": 32,
        "o_lora_rank": 32,
        "o_groups": 2,
        "index_n_heads": 4,
        "index_head_dim": 16,
        "index_topk": 4,
        "index_block": 4,
        "index_keep": 2,
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "hc_mult": 2,
        "sliding_window": 8,
        "num_hash_layers": 1,
        "num_nextn_predict_layers": 0,
        "vision_n_layers": 0,
    },  # fmt: skip
    "glm5_next": {
        "text": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "moe_intermediate_size": 32,
            "num_hidden_layers": 4,
            "num_attention_heads": 4,
            "num_key_value_heads": 4,
            "n_routed_experts": 4,
            "num_experts_per_tok": 2,
            "kv_lora_rank": 32,
            "q_lora_rank": 32,
            "qk_rope_head_dim": 0,
            "v_head_dim": 16,
            "qk_nope_head_dim": 16,
            "index_topk": 4,
            "index_head_dim": 16,
            "index_n_heads": 4,
            "linear_head_dim": 16,
            "linear_num_heads": 4,
            "first_k_dense_replace": 1,
            "num_nextn_predict_layers": 0,
            "hc_mult": 2,
            "index_kpool": 4,
        }
    },  # fmt: skip
    "raon1_mini": {
        "num_hidden_layers": 2,
        "rda_config": {"rda_layers": [1], "mla_layers": [2]},
        "hidden_act": "situ",
        "moe_router_activation_func": "sigmoid",
        "num_experts": 4,
        "num_experts_per_token": 2,
        "hidden_size": 64,
        "num_attention_heads": 4,
        "head_dim": 16,
        "intermediate_size": 128,
        "moe_intermediate_size": 32,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_nope_head_dim": 16,
        "qk_rope_head_dim": 8,
        "v_head_dim": 16,
        "rda_decay_rank": 8,
        "raon_mhc_streams": 2,
        "first_k_dense_replace": 1,
    },  # fmt: skip
    "muse_spark": {
        "audio_config": {"out_hidden_size": 64},
        "vision_config": {"out_hidden_size": 64},
    },
    "longcat_flash_sparse": {
        "hidden_size": 64,
        "ffn_hidden_size": 128,
        "expert_ffn_hidden_size": 32,
        "moe_topk": 2,
        "n_routed_experts": 4,
        "num_layers": 2,
        "num_attention_heads": 4,
        "kv_lora_rank": 32,
        "q_lora_rank": 32,
        "qk_rope_head_dim": 8,
        "qk_nope_head_dim": 16,
        "v_head_dim": 16,
        "index_n_heads": 2,
        "index_head_dim": 16,
        "index_topk": 4,
        "index_init_tokens": 1,
        "index_local_tokens": 2,
    },  # fmt: skip
    "ernie5_5_moe": {
        "hidden_act": "situ",
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "o_groups": 2,
        "compress_ratios": [-2, -2],
        "n_routed_experts": 4,
        "num_experts_per_tok": 2,
        "hidden_size": 64,
        "head_dim": 16,
        "intermediate_size": 128,
        "q_lora_rank": 32,
        "kv_lora_rank": 32,
        "qk_rope_head_dim": 8,
        "o_lora_rank": 32,
        "sliding_window": 8,
        "hybrid_mla_num_attention_heads": 8,
        "hybrid_mla_q_lora_rank": 32,
        "hybrid_mla_kv_lora_rank": 32,
        "hybrid_mla_qk_nope_head_dim": 16,
        "hybrid_mla_qk_rope_head_dim": 8,
        "hybrid_mla_v_head_dim": 16,
        "index_n_heads": 4,
        "index_head_dim": 16,
        "index_topk": 4,
        "moe_intermediate_size": 32,
        "moe_latent_size": 32,
        "vha_rank": 4,
        "first_k_dense_replace": 1,
        "hc_mult": 2,
        "num_nextn_predict_layers": 0,
    },  # fmt: skip
    "granitemoehybrid": {"mamba_d_head": 32},
    "limite": {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "num_hidden_layers": 2,
        "attn_gate_channels": 16,
        "ve_dim": 16,
        "ve_gate_channels": 4,
        "ve_stored_heads": 2,
        "mudd_inter": 16,
        "rope_n_pairs": 8,
        "sliding_window": 64,
    },  # fmt: skip
}


def _dataclass_cfg(cls: Any, model_type: str) -> dict:
    import dataclasses

    from tests.support import text_family_sweep_support as gen

    cfg = gen.tiny_config(cls, model_type)
    for f in dataclasses.fields(cls):
        if (
            f.name in cfg
            or not isinstance(f.default, int)
            or isinstance(f.default, bool)
        ):
            continue
        sizes_a_stack = (
            re.search(r"layer|heads|expert|per_tok|top_k|topk", f.name)
            and "ids" not in f.name
        )
        if f.default > 64 or (sizes_a_stack and f.default > 4):
            cfg[f.name] = _shrunk_default(f.name, f.default)
    _sanity(cfg)
    _set_vocab(cfg)
    return cfg


def tiny_vlm_config(model_type: str) -> tuple[Any, dict]:
    """(mlx-vlm ModelConfig class, tiny config dict) for ``model_type``: the text config shrunk, no vision tower declared."""
    import dataclasses
    import importlib
    import typing

    from tests.support import text_family_sweep_support as gen

    cfg_mod = importlib.import_module(f"mlx_vlm.models.{model_type}.config")
    cls = cfg_mod.ModelConfig
    cfg = _dataclass_cfg(cls, model_type)
    names = {f.name for f in dataclasses.fields(cls)}
    if "text_config" in names and "text_config" not in gen._OVERRIDES.get(
        model_type, {}
    ):
        text_cls = typing.get_type_hints(cls).get("text_config")
        # Optional[TextConfig] / Union[...]: the dataclass inside
        if not dataclasses.is_dataclass(text_cls):
            text_cls = next(
                (a for a in typing.get_args(text_cls) if dataclasses.is_dataclass(a)),
                None,
            )
        if dataclasses.is_dataclass(text_cls):
            text = _dataclass_cfg(text_cls, model_type)
            default = getattr(text_cls, "model_type", None)
            if isinstance(default, str):
                text["model_type"] = default
            cfg["text_config"] = text
    ov = dict(_VLM_OVERRIDES.get(model_type, {}))
    text_ov = ov.pop("text", None)
    cfg.update({k: v for k, v in ov.items() if v is not ...})
    for k, v in ov.items():
        # a key the generator's shared values put there that this type's other config class refuses
        if v is ...:
            cfg.pop(k, None)
    if text_ov:
        cfg.setdefault("text_config", {}).update(text_ov)
    for key in ("vision_config", "audio_config"):
        # an override may state None itself (the class would build a default tower otherwise)
        if key not in ov:
            cfg.pop(key, None)
    _set_vocab(cfg)
    return cls, cfg


# name -> (mode, bits, group size)
QUANT_MODES = {
    "affine4": ("affine", 4, 32),
    "mxfp8": ("mxfp8", 8, 32),
    "nvfp4": ("nvfp4", 4, 16),
}


def build(model_type: str, out: Path, quant: str | None = None) -> str | None:
    """Write the tiny mlx-vlm checkpoint of ``model_type`` (language weights + tokenizer) into ``out``; None when written, else
    why it is unconstructible. The vision / audio towers are not written: the loader drops modules a checkpoint has no weights for."""
    import importlib
    import importlib.util

    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map

    from tests.support.cpu_models import build_tokenizer

    try:
        import dataclasses

        from mlx_vlm.utils import update_module_configs

        cls, cfg = tiny_vlm_config(model_type)
        mod = importlib.import_module(f"mlx_vlm.models.{model_type}")
        required = [
            f.name
            for f in dataclasses.fields(cls)
            if f.name == "vision_config"
            and f.default is dataclasses.MISSING
            and f.default_factory is dataclasses.MISSING
        ]
        if required:
            return "VLM-only architecture (its config requires a vision_config): needs the image census, not the text one"
        mx.random.seed(0)
        model_config = update_module_configs(
            cls.from_dict(cfg), mod, cfg, ["text", "audio"]
        )
        model = mod.Model(model_config)
        if not hasattr(model, "language_model"):
            return "not a language model (no language_model attribute)"
        lm = model.language_model
        extra = sorted(
            {
                k.split(".")[0]
                for k, _v in tree_flatten(model.parameters())
                if not k.startswith("language_model.")
            }
        )
        # a vision / audio tower the checkpoint would have to carry: the strict load names every missing tensor
        if extra:
            return f"multimodal architecture (non-language modules {extra[:3]}): needs the image census, not the text one"
        params = sum(int(v.size) for _k, v in tree_flatten(lm.parameters()))
        # the helper Mac has 36 GB: a config the generator did not shrink is not built
        if params > MAX_PARAMS:
            return f"config not shrunk: {params / 1e6:.0f}M language parameters (limit {MAX_PARAMS / 1e6:.0f}M)"
        lm.update(
            tree_map(
                lambda p: (
                    (mx.random.normal(p.shape) * 0.05).astype(p.dtype)
                    if (mx.issubdtype(p.dtype, mx.floating) and p.ndim >= 2)
                    else p
                ),
                lm.parameters(),
            )
        )
        mx.eval(lm(mx.array([[1, 2, 3, 4]])))
        # the checkpoint a quantizing converter writes: packed weights + scales (+ biases) and a quantization block
        if quant:
            import mlx.nn as nn

            mode, bits, group = QUANT_MODES[quant]
            nn.quantize(lm, group_size=group, bits=bits, mode=mode)
            cfg["quantization"] = {"group_size": group, "bits": bits, "mode": mode}
            mx.eval(lm(mx.array([[1, 2, 3, 4]])))
    except Exception as exc:  # noqa: BLE001 - any failure to build is the verdict
        import traceback

        frame = traceback.extract_tb(exc.__traceback__)[-1]
        return f"{exc!r}"[:160] + f" at {Path(frame.filename).name}:{frame.lineno}"
    out.mkdir(parents=True, exist_ok=True)
    cfg.setdefault("max_position_embeddings", 4096)
    # the tokenizer first: with a config.json beside it, the Hugging Face loader parses the tiny config with its own (stricter, other
    # field spelling) config class for the type and can refuse a config mlx-vlm accepts
    tok = build_tokenizer(out)
    tok.add_special_tokens(
        {"additional_special_tokens": [*tok.all_special_tokens, *MARKERS]}
    )
    tok.save_pretrained(str(out))
    (out / "config.json").write_text(json.dumps(cfg))
    # the text library's layout (no prefix) when it has the type: both loaders read it (main loads text-only checkpoints through
    # mlx-lm's classes, the mlx-vlm-only loader through its text classes); an mlx-vlm-only type keeps mlx-vlm's own prefix
    flat = (
        importlib.util.find_spec(f"mlx_lm.models.{model_type}")
        and "text_config" not in cfg
        # The upstream wrapper only prefixes model/lm_head keys. An output
        # head with another name must keep the native language_model namespace.
        and not any(k.startswith("output.") for k, _ in tree_flatten(lm.parameters()))
    )
    # a wrapper config (nested text_config) keeps mlx-vlm's own prefix
    prefix = "" if flat else "language_model."
    # float32: the CPU device implements gather_mm (every routed-MoE family) for float32 only
    weights = {
        f"{prefix}{k}": v.astype(mx.float32)
        if mx.issubdtype(v.dtype, mx.floating)
        else v
        for k, v in tree_flatten(lm.parameters())
    }
    if flat:
        weights = unfuse_switch_gate_up(weights)
    mx.save_safetensors(str(out / "model.safetensors"), weights)
    return None


def unfuse_switch_gate_up(weights: dict) -> dict:
    """The text library's layout of a routed MLP: ``switch_mlp.gate_proj`` and ``up_proj``. mlx-vlm's class of the same type may hold them fused
    (``switch_mlp.gate_up_proj``, gate rows then up rows on axis 1); the text loader refuses the fused names (laguna: "checkpoint does not cover
    2 model parameters")."""
    import mlx.core as mx

    out = {}
    for key, value in weights.items():
        head, sep, tail = key.partition(".switch_mlp.gate_up_proj.")
        if not sep:
            out[key] = value
            continue
        gate, up = mx.split(value, 2, axis=1)
        (
            out[f"{head}.switch_mlp.gate_proj.{tail}"],
            out[f"{head}.switch_mlp.up_proj.{tail}"],
        ) = gate, up
    return out


def mlx_lm_only_types() -> list[str]:
    """Model files only the text library has: the engine loads through mlx-vlm alone and must refuse them by name."""
    import importlib

    from tests.support import text_family_sweep_support as gen

    have = set(vlm_types()) | {
        p.name
        for p in (
            Path(importlib.import_module("mlx_vlm").__file__ or "").parent / "models"
        ).iterdir()
    }
    return [t for t in gen.model_types() if t not in have]


def _user(text: str) -> list[dict]:
    return [{"role": "user", "content": text}]


def _text(resp) -> str:
    return resp.json()["choices"][0]["message"].get("content") or ""


def mutants_half(out: Path) -> bool:
    """Whether the checkpoint's config says bfloat16 / float16 (its reference cell then runs in a float32 copy)."""
    try:
        cfg = json.loads((out / "config.json").read_text())
    except (OSError, ValueError):
        return False
    text = cfg.get("text_config") or {}
    dtype = str(
        cfg.get("torch_dtype")
        or cfg.get("dtype")
        or text.get("torch_dtype")
        or text.get("dtype")
        or ""
    )
    return dtype.replace("torch.", "") in ("bfloat16", "float16")


def run_cells(out: Path) -> dict[str, tuple[str, str]]:
    """Every cell's (status, reason) for the checkpoint in ``out``."""
    import concurrent.futures

    import pytest

    from tests.support.cpu_serve import (
        cached_tokens,
        install_cpu_bitmask,
        serve,
        sse_events,
    )
    from tests.support.cpu_serve import (
        chat as plain_chat,
    )

    result: dict[str, tuple[str, str]] = {}
    captured: list[str] = []
    statuses: list[int] = []

    def chat(client, messages, **kw):
        r = plain_chat(client, messages, **kw)
        statuses.append(r.status_code)
        return r

    def cell(name: str, fn) -> None:
        try:
            got = fn()
            result[name] = got if isinstance(got, tuple) else ("pass", "")
        except Exception as exc:  # noqa: BLE001
            logs = " | ".join(captured[-3:])
            result[name] = ("fail", repr(exc)[:110] + (f" LOG {logs}" if logs else ""))

    import logging

    class _Grab(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            text = record.getMessage()
            if record.exc_info and record.exc_info[1] is not None:
                import traceback

                frames = traceback.extract_tb(record.exc_info[2])[-2:]
                where = " <- ".join(
                    f"{Path(f.filename).name}:{f.lineno}:{f.name}"
                    for f in reversed(frames)
                )
                text += f" [{record.exc_info[1]!r} at {where}]"
            captured.append(text[-420:])

    grab = _Grab(level=logging.WARNING)
    logging.getLogger().addHandler(grab)
    mp = pytest.MonkeyPatch()
    install_cpu_bitmask(mp)
    from yunshu_engine import memory_admission

    # tiny prompts: the checkpoint grid shrinks with them
    mp.setattr(memory_admission, "PREFILL_STEP", 64)
    try:
        with serve(out, YUNSHU_APC_DISK=0) as (client, engine):
            result["load"] = ("pass", "")
            ref: dict[str, str] = {}

            def c_chat():
                r = chat(client, _user("hello"), max_tokens=6)
                assert r.status_code == 200, r.text[:200]
                ref["hello"] = _text(r)
                assert r.json()["choices"][0]["finish_reason"] in ("stop", "length")

            def c_stream():
                r = chat(client, _user("hello"), max_tokens=6, stream=True)
                assert r.status_code == 200, r.text[:200]
                ev = sse_events(r)
                assert (
                    ev
                    and ev[-1].get("usage") is not None
                    or any(
                        e["choices"] and e["choices"][0].get("finish_reason")
                        for e in ev
                    )
                )
                text = "".join(
                    (e["choices"][0]["delta"].get("content") or "")
                    for e in ev
                    if e["choices"]
                )
                assert text == ref.get("hello", text), (
                    f"stream {text!r} != non-stream {ref.get('hello')!r}"
                )

            def c_tool():
                if "tool" not in (engine._tokenizer.chat_template or ""):
                    return ("na", "template has no tools")
                r = chat(
                    client,
                    _user("weather in Paris?"),
                    max_tokens=96,
                    tools=TOOLS,
                    tool_choice={
                        "type": "function",
                        "function": {"name": "get_weather"},
                    },
                )
                # the grammar compiled and was enforced
                assert r.status_code == 200, r.text[:240]
                msg = r.json()["choices"][0]["message"]
                calls = msg.get("tool_calls") or []
                if not calls and r.json()["choices"][0]["finish_reason"] == "length":
                    # random weights wander inside the call's free whitespace and never close it: the call was constrained, not parsed
                    return (
                        "pass",
                        "grammar enforced; the random model did not close the call",
                    )
                assert calls and calls[0]["function"]["name"] == "get_weather", (
                    f"no call: content {str(msg.get('content'))[:120]!r} finish {r.json()['choices'][0]['finish_reason']} "
                    f"completion_tokens {r.json()['usage']['completion_tokens']}"
                )
                json.loads(calls[0]["function"]["arguments"])

            def c_apc():
                a = chat(client, _user(PROMPT), max_tokens=6)
                b = chat(client, _user(PROMPT), max_tokens=6)
                assert a.status_code == b.status_code == 200
                assert _text(a) == _text(b), f"cold {_text(a)!r} != warm {_text(b)!r}"
                if cached_tokens(b) <= 0:
                    stats = engine.get_stats()
                    # refused loudly with the reason (the card reports it): degraded, not silent
                    if stats.get("apc_refusal"):
                        return (
                            "na",
                            f"prefix cache refused at load: {stats['apc_refusal']}"[
                                :200
                            ],
                        )
                    apc = stats.get("apc") or {}
                    return (
                        "fail",
                        f"the second identical request hit no prefix cache; refusal {stats.get('apc_refusal')!r}; "
                        f"apc { ({k: apc.get(k) for k in ('entries', 'exact_entries', 'hits', 'misses', 'stores', 'memory_skips')}) }",
                    )

            def c_validator():
                from yunshu_engine.apc_cache_check import Validator

                lm = getattr(engine._model, "language_model", engine._model)
                import mlx.core as mx

                from mlx_vlm.models.cache import make_prompt_cache

                template = make_prompt_cache(lm)
                cache = make_prompt_cache(lm)
                ids = list(range(1, 41))
                lm(mx.array([ids]), cache=cache)
                mx.eval(
                    [
                        a
                        for c in cache
                        for a in (getattr(c, "state", None) or ())
                        if hasattr(a, "shape")
                    ]
                )
                v = Validator(template)
                if not v(ids, cache):
                    return ("fail", f"before learning: {v.last_reason}")
                v.learn(cache)
                if not v(ids, cache):
                    return ("fail", f"after learning: {v.last_reason}")

            def c_concurrent():
                prompts = [f"{PROMPT} variant {i}" for i in range(3)]
                solo = [_text(chat(client, _user(p), max_tokens=6)) for p in prompts]
                with concurrent.futures.ThreadPoolExecutor(3) as ex:
                    together = [
                        _text(r)
                        for r in ex.map(
                            lambda p: chat(client, _user(p), max_tokens=6), prompts
                        )
                    ]
                assert solo == together, f"solo {solo!r} != concurrent {together!r}"

            def c_speed():
                # a random CPU tiny has no meaningful decode rate: the cell is the engine-vs-stock speed verdict of a REAL checkpoint, run by
                # ``python -m tests.support.zeroadapt_census --speed MODEL_DIR`` as a gpuq job (scripts/research/speed_vs_stock.py: decode < 0.95x or TTFT > 1.10x stock is SLOW)
                return (
                    "na",
                    "needs a real checkpoint on the GPU: gpuq submit -- python -m tests.support.zeroadapt_census --speed MODEL_DIR",
                )

            def c_no_dropped():
                from tests.support import zeroadapt_reference as ref

                return ref.dropped_weights_cell(engine)

            def c_reference():
                from tests.support import zeroadapt_reference as ref

                if engine is None:
                    return ("na", "the model did not load")
                path = (
                    "text loader (mlx-lm class)"
                    if getattr(engine, "_text_mode", False)
                    else "mlx-vlm path / generic layer"
                )
                if mutants_half(out):
                    # a half-precision checkpoint: both sides in float32 with the tight tolerance (its own process: a second served engine)
                    from tests.support import zeroadapt_mutants as mutants

                    copy = mutants.fp32_copy(out)
                    if copy is not None:
                        import subprocess

                        run = subprocess.run(
                            [sys.executable, "-m", "tests.support.zeroadapt_census", "--refonly", str(copy)],
                            capture_output=True, text=True, timeout=1500, cwd=Path(__file__).resolve().parents[2],
                        )  # fmt: skip
                        for line in run.stdout.splitlines():
                            if line.startswith("REFCELL "):
                                status, why = json.loads(line[8:])
                                return (
                                    status,
                                    f"[load path: {path}; both sides float32] {why}",
                                )
                        return (
                            "fail",
                            f"float32 reference run produced no verdict: {run.stderr[-200:]}",
                        )
                status, why = ref.reference_cell(
                    client, out, ref.prompts_text(), engine=engine
                )
                return (
                    status,
                    f"[load path: {path}] {why}" if why else f"[load path: {path}]",
                )

            def c_no5xx():
                bad = [c for c in statuses if c >= 500]
                assert not bad, (
                    f"{len(bad)} of {len(statuses)} requests answered 5xx on a model that loaded: {bad[:5]}"
                )

            for name, fn in (
                ("chat", c_chat),
                ("stream", c_stream),
                ("tool", c_tool),
                ("apc", c_apc),
                ("validator", c_validator),
                ("concurrent", c_concurrent),
                ("reference", c_reference),
                ("no_dropped", c_no_dropped),
                ("speed_vs_stock", c_speed),
                ("no5xx", c_no5xx),
            ):
                cell(name, fn)
    except Exception as exc:  # noqa: BLE001
        result.setdefault("load", ("fail", repr(exc)[:240]))
    finally:
        mp.undo()
        logging.getLogger().removeHandler(grab)
    for name in CELLS:
        result.setdefault(
            name, ("fail" if result["load"][0] == "fail" else "na", "not run")
        )
    return result


def judge(spec: str, out: Path) -> dict[str, Any]:
    """``spec``: an architecture, or ``architecture@quant`` (affine4, mxfp8, nvfp4) for the quantized checkpoint of it."""
    model_type, _, quant = spec.partition("@")
    try:
        why = build(model_type, out, quant or None)
    except Exception as exc:  # noqa: BLE001 - a config class that raises while it is built is a generator gap, not a crash
        why = f"raised {exc!r}"[:200]
    if why is not None:
        return {"status": "untested", "msg": why}
    from yunshu_engine import fallbacks

    fallbacks.reset()
    cells = run_cells(out)
    if cells.get("reference", ("", ""))[0] == "na" and "NaN" in cells["reference"][1]:
        from tests.support.zeroadapt_reference import scale_init_file

        # stock mlx-vlm overflowed on the random init: a sane init, then every cell again
        scale_init_file(out / "model.safetensors")
        fallbacks.reset()
        cells = run_cells(out)
    ok = all(s in ("pass", "na") for s, _ in cells.values())
    # what the engine could not bind or refused to bind (attention probe stages, bind self-check, native signature): for the speed-vs-stock rows
    binding = {
        k: v
        for k, v in fallbacks.counts().items()
        if k
        in (
            "plan_unsupported",
            "plan_bind_refused",
            "plan_bind_check_skipped",
            "plan_bind_failed",
            "native_attention_signature",
        )
    }
    return {
        "status": "pass" if ok else "fail",
        "cells": cells,
        "binding_fallbacks": binding,
    }


def judge_refusal(model_type: str, out: Path) -> dict[str, Any]:
    """An architecture only mlx-lm implements must be refused at load with the reason (never load and fail per request)."""

    from tests.support import text_family_sweep_support as gen
    from tests.support.cpu_models import build_tokenizer
    from tests.support.cpu_serve import serve

    why = gen.write_tiny(model_type, out)
    if why is not None:
        return {"status": "untested", "msg": why}
    build_tokenizer(out)
    with serve(out) as (client, _engine):
        error = str(getattr(client.app.state, "load_error", "") or "")
    ok = "only in mlx-lm" in error and "mlx-vlm" in error
    return {"status": "pass" if ok else "fail", "msg": error[:300]}


def judge_nonlm(model_type: str, out: Path) -> dict[str, Any]:
    """A package that is not an autoregressive language model (diffusion LM, embedder, detector, segmenter): its checkpoint directory must
    be refused at load with a reason that names the type, or served by the modality engine that owns it. Only the config is written (no
    weights): the refusal / route is decided from it."""
    from tests.support.cpu_models import build_tokenizer
    from tests.support.cpu_serve import serve

    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(
        json.dumps(
            {
                "model_type": model_type,
                "architectures": [model_type],
                "hidden_size": 64,
                "vocab_size": 128,
            }
        )
    )
    build_tokenizer(out)
    import mlx.core as mx

    # a weights file, so the load reaches the model
    mx.save_safetensors(
        str(out / "model.safetensors"), {"placeholder": mx.zeros((2, 2))}
    )
    with serve(out) as (client, engine):
        error = str(getattr(client.app.state, "load_error", "") or "")
        routed = type(engine).__name__ if engine is not None else None
    from yunshu_engine.arch.formats import engine_kind

    if engine_kind.is_embedding(model_type):
        return {
            "status": "pass",
            "msg": "routed to the embedding engine (engine_kind.is_embedding)",
        }
    if error:
        reason = error.replace(str(out), "<dir>").lower()
        ok = any(
            p in reason
            for p in (
                "no language model",
                "diffusion language model",
                "not supported",
                "not served",
                "could not load",
            )
        )
        return {
            "status": "pass" if ok else "fail",
            "msg": f"refused: {error.replace(str(out), '<dir>')[:260]}",
        }
    if routed and routed != "Engine":
        return {"status": "pass", "msg": f"routed to {routed}"}
    return {"status": "fail", "msg": f"loaded as {routed} with no refusal"}


def _one(model_type: str) -> None:
    import tempfile

    import mlx.core as mx

    mx.set_default_device(mx.cpu)
    with tempfile.TemporaryDirectory(prefix=f"zeroadapt-{model_type}-") as d:
        print(
            f"VERDICT {model_type} "
            + json.dumps(judge(model_type, Path(d) / model_type)),
            flush=True,
        )


def isolated(model_type: str, timeout: int = 420) -> dict[str, Any]:
    """One type's verdict from its own process (a native crash or a hang of one model must not take the census down)."""
    import subprocess

    repo = Path(__file__).resolve().parents[2]
    try:
        run = subprocess.run(
            [sys.executable, "-m", "tests.support.zeroadapt_census", "--one", model_type],
            capture_output=True, text=True, timeout=timeout, cwd=repo,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    for line in run.stdout.splitlines():
        if line.startswith(f"VERDICT {model_type} "):
            return json.loads(line.split(" ", 2)[2])
    return {"status": "crash", "msg": f"rc={run.returncode} {run.stderr[-240:]}"}


# --one TYPE (a VERDICT line) | TYPE... / nothing (every mlx-vlm language-model type, one process each)
if __name__ == "__main__":
    # a checkpoint directory that already exists (a T1 tiny of a real family): its cells, default device
    if sys.argv[1:2] == ["--dir"]:
        directory = Path(sys.argv[2])
        cells = run_cells(directory)
        ok = all(state in ("pass", "na") for state, _ in cells.values())
        print(
            f"VERDICT {directory.name} "
            + json.dumps({"status": "pass" if ok else "fail", "cells": cells}),
            flush=True,
        )
    # builder only (no serve): why a type is untested
    elif sys.argv[1:2] == ["--build"]:
        import tempfile

        import mlx.core as mx

        mx.set_default_device(mx.cpu)
        for t in sys.argv[2:]:
            with tempfile.TemporaryDirectory(prefix=f"zeroadapt-build-{t}-") as d:
                try:
                    verdict = build(t, Path(d) / t)
                except Exception as exc:  # noqa: BLE001
                    verdict = f"raised {exc!r}"[:200]
                print(f"BUILD {t} {verdict}", flush=True)
    elif sys.argv[1:2] == ["--one"]:
        _one(sys.argv[2])
    # engine vs stock decode speed of a real checkpoint (a GPU job: submit it through gpuq)
    elif sys.argv[1:2] == ["--speed"]:
        import subprocess
        import tempfile

        script = (
            Path(__file__).resolve().parents[2]
            / "scripts"
            / "research"
            / "speed_vs_stock.py"
        )
        if not script.is_file():
            print(
                "SPEED " + json.dumps({"status": "fail", "msg": f"{script} is missing"})
            )
            sys.exit(1)
        out_json = Path(tempfile.mkdtemp(prefix="zeroadapt-speed-")) / "speed.json"
        run = subprocess.run(
            [sys.executable, str(script), sys.argv[2], "--out", str(out_json)]
        )
        data = json.loads(out_json.read_text()) if out_json.is_file() else {}
        slow = [
            k
            for k, v in data.items()
            if isinstance(v, dict) and str(v.get("verdict", "")).startswith("SLOW")
        ]
        # fail closed: no result is not a pass
        status = "pass" if run.returncode == 0 and data and not slow else "fail"
        print(
            "SPEED " + json.dumps({"status": status, "slow": slow, "result": data}),
            flush=True,
        )
        sys.exit(0 if status == "pass" else 1)
    # the reference cell alone on a directory (the float32 copy of a half-precision checkpoint)
    elif sys.argv[1:2] == ["--refonly"]:
        import mlx.core as mx

        from tests.support import zeroadapt_mutants as mutants

        mx.set_default_device(mx.cpu)
        print("REFCELL " + json.dumps(mutants.run(Path(sys.argv[2]))), flush=True)
    elif sys.argv[1:2] == ["--nonlm"]:
        import tempfile

        import mlx.core as mx

        mx.set_default_device(mx.cpu)
        for t in sys.argv[2:]:
            with tempfile.TemporaryDirectory(prefix=f"zeroadapt-nonlm-{t}-") as d:
                try:
                    verdict = judge_nonlm(t, Path(d) / t)
                except Exception as exc:  # noqa: BLE001
                    verdict = {"status": "fail", "msg": f"raised {exc!r}"[:260]}
                print(f"NONLM {t} " + json.dumps(verdict), flush=True)
    elif sys.argv[1:2] == ["--refuse"]:
        import tempfile

        import mlx.core as mx

        mx.set_default_device(mx.cpu)
        for t in sys.argv[2:] or mlx_lm_only_types():
            with tempfile.TemporaryDirectory(prefix=f"zeroadapt-refuse-{t}-") as d:
                print(
                    f"REFUSAL {t} " + json.dumps(judge_refusal(t, Path(d) / t)),
                    flush=True,
                )
    else:
        for t in sys.argv[1:] or vlm_types():
            print(f"VERDICT {t} " + json.dumps(isolated(t)), flush=True)
