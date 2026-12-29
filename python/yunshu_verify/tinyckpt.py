"""Tiny random-weight checkpoints of the real architectures (verification tier T1): `python -m yunshu_verify.tinyckpt build ARCH`.

A tiny checkpoint is built from a real checkpoint's own ``config.json`` and its safetensors headers (the oracle): same model classes,
same layer types, same MTP head, same quantization format and per-module bit overrides, a few layers, a small hidden width and few
experts, random weights. Bit-identity and scheduling bugs (a prefill split, an APC restore, spec on != off) are structural, so real
weights are not needed; load time is seconds and a check is under a minute.

``check_against_real`` compares the tiny key set, dtypes and ranks with the real header (layers beyond the tiny depth and the extra
n-gram shards folded away): a tiny that does not have the real tensor layout would run a different code path and prove nothing.
The pure helpers (profile, header reading, comparison) need no MLX; ``build`` does.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

from . import paths

TINY_ROOT = paths.TINY_ROOT  # `tiny://<arch>` resolves to TINY_ROOT/<arch>
SEED = 20261117
MTP_PREFIXES = ("mtp.", "language_model.mtp.")

# what each architecture keeps from the real config and what it shrinks. Anything not listed stays real: head counts and head dims
# stay (the fused kernels gate on them: head_dim 256, 12 query heads per key head, the GDN head dims).
PROFILES: dict[str, dict] = {
    "flashnext": {
        "source": str(paths.MODELS_SECONDARY) + "/Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp",
        "hf_repo": "Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp",
        "revision": "3c64bf1fad66c7cbdf9c1ac45a46efe11964a260",
        "drafter": "qwen4",
        "mtp_prefix": "mtp.",
        "logit_gain": 40.0,
        "vision": {"depth": 2},
        "text": {
            "num_hidden_layers": 8,
            "num_experts": 32,
            "ngram_vocab_size_base": 40000,
            "split_ngram_parts": 16,
        },
    },
    # the same Flash-Next architecture with no PLE layer (an empty ``ple_layer_ids``, a Qwen4 that dropped the n-gram embedding)
    "flashnext_nople": {
        "source": str(paths.MODELS_SECONDARY) + "/Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp",
        "hf_repo": "Jundot/Qwen3.8-Flash-Next-oQ2.5e-mtp",
        "revision": "3c64bf1fad66c7cbdf9c1ac45a46efe11964a260",
        "drafter": "qwen4",
        "mtp_prefix": "mtp.",
        "logit_gain": 40.0,
        "vision": {"depth": 2},
        "text": {
            "num_hidden_layers": 8,
            "num_experts": 32,
            "ngram_vocab_size_base": 40000,
            "split_ngram_parts": 16,
            "ple_layer_ids": [],
        },
        "ignore": ("*.ple.",),
    },
    # Qwen3.8-27B: dense, 3 GDN : 1 full attention, real hidden width 5120 (the packed kernels gate on the real head dims). 8 layers keep two
    # full-attention layers; the MTP head is one decoder layer stored as ``language_model.mtp.*``.
    # the generic dense text path (mlx-lm Qwen2 class, tied head); 4 layers are enough, the head is the final norm's gain
    "generic": {
        "source": str(paths.MODELS_PRIMARY) + "/Qwen2.5-3B-Instruct-4bit",
        "hf_repo": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "revision": "4f83f8f146fdf28b512a06562b671d7af4fab457",
        "builder": "text",
        "logit_gain": 40.0,
        "gain_via": "final_norm",
        "final_norm_key": "model.norm.weight",
        "text": {"num_hidden_layers": 4},
        # a LoRA adapter beside the weights (adapters/tiny-lora): the served per-request adapter path (engagement counter lora_adapters)
        "adapter": {
            "name": "tiny-lora",
            "rank": 4,
            "scale": 20.0,
            "targets": ["self_attn.q_proj", "self_attn.v_proj"],
            "init": 0.05,
        },
    },
    # the generic dense text path with QK-norm (mlx-lm Qwen3 class: q_norm / k_norm, no qkv bias): the Qwen2.5-3B shapes under the qwen3 model type
    "qwen3dense": {
        "source": str(paths.MODELS_PRIMARY) + "/Qwen2.5-3B-Instruct-4bit",
        "hf_repo": "mlx-community/Qwen2.5-3B-Instruct-4bit",
        "revision": "4f83f8f146fdf28b512a06562b671d7af4fab457",
        "builder": "text",
        "logit_gain": 40.0,
        "gain_via": "final_norm",
        "final_norm_key": "model.norm.weight",
        "text": {
            "num_hidden_layers": 4,
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "head_dim": 128,
        },
    },
    # MiniCPM5-2B: OpenBMB's model exported under the ``llama`` type by the converter (see model_identity — the architecture does not rename the
    # model), so the generic dense text path builds it from its own class. 42 layers -> 4; the head is untouched.
    "minicpm5": {
        "source": str(paths.MODELS_PRIMARY) + "/MiniCPM5-2B-mlx-4Bit",
        "hf_repo": "mlx-community/MiniCPM5-2B-mlx-4Bit",
        "revision": "86ad5182c5a8532a4681ab972011d34c3b89477a",
        "builder": "text",
        "logit_gain": 40.0,
        "gain_via": "final_norm",
        "final_norm_key": "model.norm.weight",
        "text": {"num_hidden_layers": 4},
    },
    # Gemma-4 E4B bf16: per-layer-input embeddings, sliding/full layers, shared-KV tail, vision and audio towers shrunk
    "gemma4": {
        "source": str(paths.MODELS_PRIMARY) + "/gemma-4-e4b-it-bf16",
        "hf_repo": "mlx-community/gemma-4-e4b-it-bf16",
        "revision": "eec12d0899edea9b738ab1009af9159cdfd70d71",
        "vision": {"num_hidden_layers": 2},
        "audio": {"num_hidden_layers": 2},
        "logit_gain": 40.0,
        "gain_via": "final_norm",
        "text": {"num_hidden_layers": 8, "num_kv_shared_layers": 2},
    },
    # GLM-5.3 Flash (glm5_next): KDA linear layers + DSA sparse layers, hyper-connections, dense first layers, routed + shared experts. The MTP head
    # is left out of this one (see ``glm5_mtp`` for the same checkpoint with its head): spec-off structure only.
    "glm5": {
        "source": str(paths.MODELS_PRIMARY) + "/Jundot/GLM-5.3-Flash-oQ2e-mtp",
        "hf_repo": "Jundot/GLM-5.3-Flash-oQ2e-mtp",
        "revision": "1ded42263305c0389534aa9a0f8905d373ef1e19",
        "builder": "header",
        "ignore": ("language_model.mtp.",),
        "vision": {"depth": 2},
        "logit_gain": 40.0,
        "layer_lists": ["indexer_types", "layer_types", "mlp_layer_types"],
        "index_lists": [
            "linear_attn_config.kda_layers",
            "linear_attn_config.full_attn_layers",
        ],
        "text": {"num_hidden_layers": 8, "n_routed_experts": 16},
    },
    # DeepSeek-V4 Flash (flat config): compressed/indexed attention by `compress_ratios`, hash-routed first layers (`tid2eid`), mxfp8 attention.
    # Same MTP/DSpark note as glm5.
    "dsv4": {
        "source": str(paths.MODELS_PRIMARY) + "/DeepSeek-V4-Flash-0731-oQ2e-mtp",
        "hf_repo": "Jundot/DeepSeek-V4-Flash-0731-oQ2e-mtp",
        "revision": "ec46734e00b9248a56f8bf5f7b6dc5b52bb9bcd2",
        "builder": "header",
        "lm_head_key": "lm_head",
        "ignore": ("mtp.",),
        "logit_gain": 40.0,
        "layer_lists": ["compress_ratios"],
        "text": {
            "num_hidden_layers": 8,
            "n_routed_experts": 16,
            "dspark_target_layer_ids": [5, 6, 7],
        },
    },
    # Qwen3.5 MoE (routed experts + shared expert) on the packed Qwen3.5 layer, 4-bit; the checkpoint carries no MTP head
    "qwen35_moe": {
        "source": str(paths.MODELS_SECONDARY) + "/Qwen3.5-35B-A3B-4bit",
        "hf_repo": "mlx-community/Qwen3.5-35B-A3B-4bit",
        "revision": "1e20fd8d42056f870933bf98ca6211024744f7ec",
        "vision": {"depth": 2},
        "mirror_dtypes": True,
        "logit_gain": 40.0,
        "gain_via": "final_norm",
        "final_norm_key": "language_model.model.norm.weight",
        "text": {"num_hidden_layers": 8, "num_experts": 16},
    },
    # Gemma 3 text (mlx-lm): sliding-window layers with a full one every sixth, so twelve keep two full layers
    "gemma3": {
        "source": str(paths.MODELS_SECONDARY) + "/gemma-3-1b-it-4bit",
        "hf_repo": "mlx-community/gemma-3-1b-it-4bit",
        "revision": "2d44e83dc9e80843d22fb941d3d699a0b1351aa6",
        "builder": "text",
        "mirror_dtypes": True,
        "logit_gain": 40.0,
        "gain_via": "final_norm",
        "final_norm_key": "model.norm.weight",
        "text": {"num_hidden_layers": 12},
    },
    # Idefics3 (SmolVLM): a bf16 vision-language model on the generic layer
    "idefics3": {
        "source": str(paths.MODELS_PRIMARY)
        + "/mlx-community/SmolVLM-256M-Instruct-bf16",
        "hf_repo": "mlx-community/SmolVLM-256M-Instruct-bf16",
        "revision": "cfe17933371986666073f450510d9e40d6157b13",
        "vision": {"num_hidden_layers": 2},
        "text": {"num_hidden_layers": 4},
    },
    "clef": {
        "source": str(paths.MODELS_PRIMARY) + "/Clef-MLX/Clef-MLX-4bit",
        "hf_repo": "mlx-community/clef-4bit",
        "revision": "b973b6f405d02f8e9b83208c7e82ddf43a742eb6",
        "separate_joint_head": True,
        "vision": {
            "depth": 2,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_heads": 4,
            "out_hidden_size": 1024,
        },
        "text": {
            "num_hidden_layers": 4,
            "hidden_size": 1024,
            "intermediate_size": 2048,
        },
        "logit_gain": 40.0,
        "gain_via": "final_norm",
    },
    "lfm2_vl": {
        "source": str(paths.MODELS_PRIMARY) + "/D1/d1-3B",
        "sanitize_header": True,
        "hf_repo": "LiquidAI/d1-3B",
        "revision": "05b80faf55536582ad5ffb2da7456f6a653acf71",
        "vision": {
            "num_hidden_layers": 2,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_attention_heads": 4,
        },
        "text": {
            "num_hidden_layers": 3,
            "hidden_size": 512,
            "block_dim": 512,
            "conv_dim": 512,
            "intermediate_size": 1024,
            "block_ffn_dim": 1024,
            "num_attention_heads": 8,
            "num_heads": 8,
            "num_key_value_heads": 2,
        },
        "logit_gain": 40.0,
        "gain_via": "final_norm",
        "final_norm_key": "language_model.model.embedding_norm.weight",
    },
    "qwen35": {
        "source": str(paths.MODELS_PRIMARY) + "/Jundot/Qwen3.8-27B-oQ4e-mtp",
        "hf_repo": "Jundot/Qwen3.8-27B-oQ4e-mtp",
        "revision": "836759eefbef7ef588a5ffd44cc59a640808f944",
        "drafter": "qwen3_5",
        "mtp_prefix": "language_model.mtp.",
        "logit_gain": 40.0,
        "vision": {"depth": 2},
        "text": {"num_hidden_layers": 8},
    },
}


# The QSA indexer with the official Qwen4-Exp head count (vllm-sail#362: 8 heads; the local checkpoint has 4). Same source and layout as
# ``flashnext``; only ``indexer_n_heads`` changes, so the indexer's q projection is (8 + 1) * 128 rows instead of (4 + 1) * 128.
# the same GLM-5.3 architecture with the checkpoint's own one-layer MTP head (``language_model.mtp.0.*``, real tensor layout, tiny expert axis):
# the generic layer's MtpHead renames it into the upstream ``glm5_next_mtp`` drafter, so spec decode has a head to run on a T1 checkpoint
PROFILES["glm5_mtp"] = {
    **{k: v for k, v in PROFILES["glm5"].items() if k != "ignore"},
}
# the official Qwen4-35B-A3B release (model_type qwen4_moe): the Flash-Next architecture with 16 heads and hc_lowrank 256; the shipped
# tokenizer files (tiktoken.model, no tokenizer.json) are copied, so the tiny checkpoint exercises tokenizer_dir and the chat encoder
PROFILES["qwen4_moe"] = {
    **PROFILES["flashnext"],
    "source": str(paths.MODELS_PRIMARY) + "/mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    "hf_repo": "mlx-community/Qwen4-35B-A3B-oQ4e-mtp",
    "revision": "b2ba2a33a33b9885ec2795ad418bcf54735499d1",
    "text": {**PROFILES["flashnext"]["text"], "ngram_vocab_size_base": 40000},
}
# A few hundred MB: the same Qwen4 layout with synthetic weights from the real header (hidden 512, 32 experts routed 8 of 32 (the router's top-k kernel needs at least 32), one vision block
# projecting to 512, a 1000-row n-gram table). Eight layers stay: the norm convention gate wants at least eight, and the MTP head is kept.
PROFILES["qwen4_moe_small"] = {
    **PROFILES["qwen4_moe"],
    "builder": "header",
    "text": {
        **PROFILES["qwen4_moe"]["text"],
        "num_experts": 32,
        "ngram_vocab_size_base": 1000,
        "split_ngram_parts": 4,
        "hidden_size": 512,
        "intermediate_size": 1024,
    },
    "vision": {"depth": 1, "out_hidden_size": 512},
    "ple_constants": True,
    "narrow": {
        "hidden": [2048, 512],
        "ngram_rows": 4224,
        "wide": ["hyper_connection", ".ple.", "pre_fc_norm_hidden"],
        "skip_in": [".ple."],
    },
}
PROFILES["flashnext_idx8"] = {
    **PROFILES["flashnext"],
    "text": {**PROFILES["flashnext"]["text"], "indexer_n_heads": 8},
}


def discovered() -> dict:
    """Architectures with a builder module under ``yunshu_verify.tinyarch`` (``ARCH``, ``PROFILE``, ``build``)."""
    import importlib
    import pkgutil

    from . import tinyarch

    out = {}
    for m in pkgutil.iter_modules(tinyarch.__path__):
        mod = importlib.import_module(f"{tinyarch.__name__}.{m.name}")
        if hasattr(mod, "ARCH") and hasattr(mod, "build"):
            out[mod.ARCH] = mod
    return out


def arch_names() -> list[str]:
    return sorted(set(PROFILES) | set(discovered()))


def read_header(path: Path) -> dict[str, tuple[str, list[int]]]:
    """``{tensor: (dtype, shape)}`` of one safetensors file, read from its header only."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    return {k: (v["dtype"], v["shape"]) for k, v in h.items() if k != "__metadata__"}


def read_headers(model_dir: Path) -> dict[str, tuple[str, list[int]]]:
    out: dict[str, tuple[str, list[int]]] = {}
    for f in sorted(Path(model_dir).glob("*.safetensors")):
        out.update(read_header(f))
    return out


_LAYER = re.compile(r"\.layers\.(\d+)\.")
_BLOCK = re.compile(r"^vision_(?:tower|model)\.(?:blocks|encoder\.layers)\.(\d+)\.")
_SHARD = re.compile(r"\.shards\.\d+\.")


def normalize_key(key: str, layers: int, blocks: int = 10**9) -> str | None:
    """A key with its layer index kept when below ``layers`` (None when the layer is dropped) and the n-gram shard number folded."""
    b = _BLOCK.search(key)
    if b:
        return None if int(b.group(1)) >= blocks else _SHARD.sub(".shards.*.", key)
    m = _LAYER.search(key)
    if m and int(m.group(1)) >= layers and not key.startswith(MTP_PREFIXES):
        return None
    return _SHARD.sub(".shards.*.", key)


def check_against_real(
    tiny: dict,
    real: dict,
    layers: int,
    blocks: int = 10**9,
    ignore: tuple[str, ...] = (),
) -> list[str]:
    """Differences between a tiny header and the real one: a key the real checkpoint lacks or the tiny lacks, a dtype or rank that differs.
    ``ignore``: key prefixes of real tensors the tiny deliberately does not have (reported by the profile, e.g. an MTP head with no class);
    an entry starting with ``*`` is a substring instead (``*.ple.`` is every layer's PLE block)."""
    want: dict[str, tuple[str, int]] = {}
    for k, (dt, sh) in real.items():
        if ignore and (
            k.startswith(ignore)
            or any(i.startswith("*") and i[1:] in k for i in ignore)
        ):
            continue
        nk = normalize_key(k, layers, blocks)
        if nk is not None:
            want[nk] = (dt, len(sh))
    have: dict[str, tuple[str, int]] = {}
    for k, (dt, sh) in tiny.items():
        nk = normalize_key(k, layers, blocks)
        if nk is not None:
            have[nk] = (dt, len(sh))
    diffs = [f"missing in tiny: {k}" for k in sorted(set(want) - set(have))][:200]
    diffs += [f"not in real: {k}" for k in sorted(set(have) - set(want))][:200]
    diffs += [
        f"{k}: tiny {have[k]} vs real {want[k]}"
        for k in sorted(set(want) & set(have))
        if want[k] != have[k]
    ][:200]
    return diffs


def _text(cfg: dict) -> dict:
    """The language model's config: ``text_config`` of a multimodal checkpoint, the file itself for a flat text-only one."""
    return cast("dict[str, Any]", cfg.get("text_config", cfg))


def tiny_config(real_config: dict, profile: dict) -> dict:
    """The shrunken ``config.json``: real fields except the profile's text overrides, the first layers' types (and every per-layer list the
    profile names in ``layer_lists``; ``index_lists`` are lists of layer indexes, filtered below the depth), and the quantization table
    restricted to the modules the tiny model has."""
    cfg = copy.deepcopy(real_config)
    tc = _text(cfg)
    real_tc = _text(real_config)
    layers = int(profile["text"]["num_hidden_layers"])
    for k, v in profile["text"].items():
        tc[k] = v
    for part in ("vision", "audio"):
        if profile.get(part) and cfg.get(f"{part}_config"):
            cfg[f"{part}_config"].update(profile[part])
    if tc.get("layer_types"):
        tc["layer_types"] = list(real_tc["layer_types"][:layers])
    for name in profile.get("layer_lists", ()):
        if tc.get(name) is not None:
            tc[name] = list(real_tc[name][:layers])
    for path in profile.get("index_lists", ()):
        holder, _, leaf = path.rpartition(".")
        node = tc
        for part in filter(None, holder.split(".")):
            node = node[part]
        node[leaf] = [i for i in node[leaf] if i < layers]
    if tc.get("ple_layer_ids"):
        tc["ple_layer_ids"] = [i for i in tc["ple_layer_ids"] if i <= layers]
    q = real_config.get("quantization") or real_config.get("quantization_config") or {}
    keep = {}
    for k, v in q.items():
        m = _LAYER.search(k) if isinstance(v, dict) else None
        if m and int(m.group(1)) >= layers and not k.startswith(MTP_PREFIXES):
            continue
        keep[k] = v
    if q:
        cfg["quantization"] = keep
        cfg["quantization_config"] = keep
    return cfg


def _quant_for(path: str, q: dict) -> dict:
    for prefix in ("", "language_model.", "language_model.model."):
        if isinstance(q.get(prefix + path), dict):
            return cast("dict[str, Any]", q[prefix + path])
    return {k: q[k] for k in ("group_size", "bits", "mode") if k in q}


def drafter_classes(kind: str):
    """``(MTPConfig, MTPDraftModel)`` of the family's native drafter (``qwen4`` = the Flash-Next family, ``qwen3_5`` = the packed Qwen3.5 head)."""
    if kind == "qwen4":
        from yunshu_engine.arch.qwen4.family import qwen4_drafter_classes

        return qwen4_drafter_classes()
    import importlib

    pkg = f"mlx_vlm.speculative.drafters.{kind}_mtp"
    cfg_mod = importlib.import_module(f"{pkg}.config")
    model_mod = importlib.import_module(f"{pkg}.{kind}_mtp")

    def pick(mod, suffix):
        return next(
            v
            for k, v in vars(mod).items()
            if isinstance(v, type)
            and k.endswith(suffix)
            and v.__module__ == mod.__name__
        )

    return pick(cfg_mod, "MTPConfig"), pick(model_mod, "MTPDraftModel")


def _make_model(cfg: dict):
    """The real mlx-vlm model class built from a (tiny) config; a flat text-only config has no sub-configs to resolve."""
    from mlx_vlm.utils import get_model_and_args, update_module_configs

    from yunshu_engine.arch import registry

    # the family's own hooks name the package a release type runs on (qwen4_moe -> the qwen4_exp package), as the engine's loader does
    built = registry.load_hooks(cfg).loader_config(copy.deepcopy(cfg))
    model_class, _ = get_model_and_args(config=copy.deepcopy(built))
    mc = model_class.ModelConfig.from_dict(copy.deepcopy(built))
    if "text_config" in built:
        mc = update_module_configs(
            mc,
            model_class,
            built,
            ["text", "vision", "perceiver", "projector", "audio"],
        )
    return model_class.Model(mc)


def _quantize(model, prefix: str, realq: set, quant: dict) -> None:
    import mlx.nn as nn

    if not quant:
        return

    def predicate(path, module):
        full = prefix + path
        if full not in realq or not hasattr(module, "to_quantized"):
            return False
        return _quant_for(full, quant)

    dflt = {k: quant[k] for k in ("group_size", "bits", "mode") if k in quant}
    nn.quantize(
        model,
        class_predicate=predicate,
        group_size=dflt["group_size"],
        bits=dflt["bits"],
        mode=dflt.get("mode", "affine"),
    )


_FLOATS = {"F16": "float16", "BF16": "bfloat16", "F32": "float32"}


def mirrored_dtypes(tiny: dict[str, str], real: dict) -> dict[str, str]:
    """``{key: dtype}`` of the tiny floating tensors whose real tensor has another floating dtype."""
    out = {}
    for key, dtype in tiny.items():
        want = real.get(key, (None,))[0]
        if want in _FLOATS and dtype in _FLOATS.values() and _FLOATS[want] != dtype:
            out[key] = _FLOATS[want]
    return out


def _mirror_dtypes(weights: dict, real: dict) -> None:
    """Cast in place to the real header's floating dtypes: a model class built at bf16 would otherwise store an fp16
    checkpoint, or an fp32 state tensor, in another dtype than the one the engine reads."""
    import mlx.core as mx

    now = {k: str(v.dtype).rsplit(".", 1)[-1] for k, v in weights.items()}
    for key, dtype in mirrored_dtypes(now, real).items():
        weights[key] = weights[key].astype(getattr(mx, dtype))


def _sharpen(weights: dict, profile: dict) -> None:
    """Random weights give near-uniform logits: every argmax is a near-tie and any last-bit difference flips it, while speculative drafts are
    never accepted. Scaling the head's quantization scales and biases (``lm_head``) or the final norm weight (``final_norm``: a tied head, or a
    plain bf16 checkpoint) sharpens the output distribution without changing any layout."""
    import mlx.core as mx

    gain = float(profile.get("logit_gain", 1.0))
    if gain == 1.0:
        return
    keys = {
        "lm_head": tuple(
            f"{profile.get('lm_head_key', 'language_model.lm_head')}.{x}"
            for x in ("scales", "biases")
        ),
        "final_norm": (
            profile.get("final_norm_key", "language_model.model.norm.weight"),
        ),
    }[profile.get("gain_via", "lm_head")]
    hit = [k for k in keys if k in weights]
    if not hit:
        raise SystemExit(f"logit_gain: none of {keys} in the tiny weights")
    for k in hit:
        weights[k] = (weights[k].astype(mx.float32) * gain).astype(weights[k].dtype)


def _valid_hash_routes(weights: dict, tc: dict, seed: int) -> None:
    """A hash-routed layer's ``tid2eid`` table maps token ids to expert ids: keep every entry a valid expert of the tiny model."""
    import mlx.core as mx

    n = int(tc.get("n_routed_experts") or tc.get("num_experts") or 0)
    for k in [k for k in weights if k.endswith(".tid2eid")]:
        weights[k] = mx.random.randint(
            0, n, weights[k].shape, key=mx.random.key(seed)
        ).astype(weights[k].dtype)


def adapter_keys(
    path: str, rank: int, shape: tuple[int, int]
) -> dict[str, tuple[int, int]]:
    """mlx-lm adapter tensor shapes of one projection of weight shape ``[out, in]``: ``lora_a`` [in, r], ``lora_b`` [r, out]."""
    out_dim, in_dim = shape
    return {f"{path}.lora_a": (in_dim, rank), f"{path}.lora_b": (rank, out_dim)}


def _adapter_shapes(model, profile: dict) -> dict[str, tuple[int, int]]:
    """``{module path: weight shape}`` of the projections the profile's adapter targets, read before quantization."""
    spec = profile.get("adapter")
    if not spec:
        return {}
    return {
        path: tuple(m.weight.shape)
        for path, m in model.named_modules()
        if hasattr(m, "weight")
        and path.endswith(tuple(spec["targets"]))
        and ".layers." in path
    }


def _write_adapter(spec: dict, shapes: dict, out: Path, seed: int) -> None:
    """``adapters/<name>/`` next to the weights: an mlx-lm LoRA adapter the engine discovers and serves per request (``lora_adapter``)."""
    import mlx.core as mx

    d = out / "adapters" / spec["name"]
    d.mkdir(parents=True, exist_ok=True)
    rank = int(spec["rank"])
    (d / "adapter_config.json").write_text(
        json.dumps(
            {
                "fine_tune_type": "lora",
                "lora_parameters": {
                    "rank": rank,
                    "scale": float(spec["scale"]),
                    "dropout": 0.0,
                },
            }
        )
    )
    mx.random.seed(seed + 1)
    tensors = {}
    for path, shape in sorted(shapes.items()):
        for key, shp in adapter_keys(path, rank, shape).items():
            tensors[key] = (
                mx.random.normal(shp) * float(spec.get("init", 0.05))
            ).astype(mx.bfloat16)
    mx.save_safetensors(str(d / "adapters.safetensors"), tensors)


def _write(
    profile: dict,
    cfg: dict,
    weights: dict,
    out: Path,
    *,
    real_header: dict | None = None,
) -> dict:
    import mlx.core as mx

    src = Path(profile["source"])
    layers = int(profile["text"]["num_hidden_layers"])
    mx.eval(list(weights.values()))
    out.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(
        str(out / "model.safetensors"), weights, metadata={"format": "mlx"}
    )
    (out / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {}, "weight_map": {k: "model.safetensors" for k in weights}}
        )
    )
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    for f in src.iterdir():
        if (
            f.is_file()
            and f.suffix not in (".safetensors",)
            and f.name
            not in (
                "config.json",
                "model.safetensors.index.json",
                "README.md",
                "LICENSE",
            )
        ):
            if f.stat().st_size < 64 * 2**20:
                shutil.copy2(f, out / f.name)
    tiny_header = read_header(out / "model.safetensors")
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[2],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = "unknown"
    metadata = {
        "source_repo": profile.get("hf_repo"),
        "revision": profile.get("revision"),
        # a Hub-fetched build reads its headers from a scratch dir that is deleted afterwards: record the repo@revision instead
        "source": profile.get("source_label") or profile["source"],
        "weights": "synthetic",
        "text": profile["text"],
        "vision": profile.get("vision"),
        "builder_commit": commit,
        "weights_bytes": (out / "model.safetensors").stat().st_size,
        "revision_note": "Hub pin; a local source revision is not independently verified",
    }
    (out / "TINY.json").write_text(json.dumps(metadata, indent=2) + "\n")
    vision = profile.get("vision") or {}
    blocks = int(vision.get("depth", vision.get("num_hidden_layers", 10**9)))
    return {
        "tensors": len(tiny_header),
        "bytes": (out / "model.safetensors").stat().st_size,
        "diffs": check_against_real(
            tiny_header,
            real_header if real_header is not None else read_headers(src),
            layers,
            blocks,
            tuple(profile.get("ignore", ())),
        ),
    }


def build_quantized_vlm(profile: dict, out: Path, *, seed: int = SEED) -> dict:
    """Instantiate the real model class (and MTP drafter class, when the profile has one) with the tiny config, quantize exactly the modules the
    real checkpoint quantizes (none for a bf16 checkpoint), save. Returns a report (tensor count, bytes, differences from the real header)."""
    import mlx.core as mx
    from mlx.utils import tree_flatten

    src = Path(profile["source"])
    cfg = tiny_config(json.loads((src / "config.json").read_text()), profile)
    real = read_headers(src)
    if profile.get("separate_joint_head"):
        for key in read_header(src / "joint_head.safetensors"):
            real.pop(key, None)
    realq = {k[: -len(".scales")] for k in real if k.endswith(".scales")}
    quant = cfg.get("quantization") or {}

    mx.random.seed(seed)
    model = _make_model(cfg)
    model.set_dtype(mx.bfloat16)
    drafter = None
    if profile.get(
        "drafter"
        # built before any quantization: the random draws keep the order the first generator used
    ):
        Q, DQ = drafter_classes(profile["drafter"])
        drafter = DQ(Q.from_dict({"text_config": copy.deepcopy(cfg["text_config"])}))
        drafter.set_dtype(mx.bfloat16)
    _quantize(model, "", realq, quant)
    if drafter is not None:
        _quantize(drafter, profile["mtp_prefix"], realq, quant)
    weights = dict(tree_flatten(model.parameters()))
    if drafter is not None:
        weights.update(
            {
                f"{profile['mtp_prefix']}{k}": v
                for k, v in cast("Any", tree_flatten(drafter.parameters()))
            }
        )
    _sharpen(weights, profile)
    _valid_hash_routes(weights, _text(cfg), seed)
    for lid in _text(cfg).get(
        "ple_layer_ids", []
    ):  # a buffer the real file stores next to the n-gram table
        key = f"language_model.model.layers.{lid - 1}.ple.ple_embedding.ngram_embedding.weight_scale"
        if key not in weights:
            weights[key] = mx.ones((1,), dtype=mx.bfloat16)
    real_header = model.sanitize(real) if profile.get("sanitize_header") else real
    if profile.get("mirror_dtypes"):
        _mirror_dtypes(weights, real_header)
    report = _write(profile, cfg, weights, out, real_header=real_header)
    if profile.get("separate_joint_head"):
        from yunshu_engine.decision_engine import expected_head_shapes

        head_cfg = {
            "hidden_size": int(_text(cfg)["hidden_size"]),
            "width": 64,
            "routing_layers": 1,
            "layers": 1,
            "heads": 4,
            "feedforward": 128,
        }
        head_weights = {
            k: mx.random.normal(shape) * 0.02
            for k, shape in expected_head_shapes(head_cfg).items()
        }
        mx.save_safetensors(str(out / "joint_head.safetensors"), head_weights)
        (out / "joint_head_config.json").write_text(
            json.dumps(head_cfg, indent=2) + "\n"
        )
    return report


def build_text_lm(profile: dict, out: Path, *, seed: int = SEED) -> dict:
    """The same for a text-only mlx-lm checkpoint (the generic dense path): the model class comes from ``mlx_lm``."""
    import mlx.core as mx
    from mlx.utils import tree_flatten
    from mlx_lm.utils import _get_classes

    src = Path(profile["source"])
    cfg = tiny_config(json.loads((src / "config.json").read_text()), profile)
    real = read_headers(src)
    realq = {k[: -len(".scales")] for k in real if k.endswith(".scales")}
    mx.random.seed(seed)
    model_class, args_class = _get_classes(config=copy.deepcopy(cfg))
    model = model_class(args_class.from_dict(copy.deepcopy(cfg)))
    model.set_dtype(mx.bfloat16)
    shapes = _adapter_shapes(model, profile)
    _quantize(model, "", realq, cfg.get("quantization") or {})
    weights = dict(tree_flatten(model.parameters()))
    _sharpen(weights, profile)
    if profile.get("mirror_dtypes"):
        _mirror_dtypes(weights, real)
    report = _write(profile, cfg, weights, out)
    if shapes:
        _write_adapter(profile["adapter"], shapes, out, seed)
    return report


# every byte below this is a finite fp8 (e4m3) and a valid packed 2/4/8-bit group
_SAFE_BYTE = 0x78


def synth_tensor(key: str, dtype: str, shape: list[int], n_experts: int, seed: int):
    """A finite random tensor for one checkpoint entry (the real dtype and shape): packed words from safe bytes, quantization scales
    positive and small, norms one, hash-route tables valid expert ids, the rest small normals."""
    import mlx.core as mx

    mx.random.seed(seed)
    shp = tuple(shape)
    if dtype == "U32":
        return mx.random.randint(0, 2**31 - 1, shp).astype(mx.uint32) & mx.array(
            0x77777777, dtype=mx.uint32
        )  # each byte < 0x78
    if dtype == "U8":
        return mx.random.randint(120, 127, shp).astype(
            mx.uint8
        )  # e8m0 scales near 1, never the NaN code 255
    if dtype in ("I32", "I64"):
        return mx.random.randint(0, max(n_experts, 1), shp).astype(
            mx.int32 if dtype == "I32" else mx.int64
        )
    dt = {"BF16": mx.bfloat16, "F32": mx.float32, "F16": mx.float16}[dtype]
    leaf = key.rsplit(".", 1)[-1]
    if leaf == "scales":
        x = mx.random.uniform(0.005, 0.02, shp)
    elif leaf == "biases" or key.endswith(".bias"):
        x = mx.random.normal(shp) * 0.01
    elif "norm" in key and leaf == "weight":
        x = mx.ones(shp)
    elif leaf in ("e_score_correction_bias", "attn_sink", "base", "dt_bias"):
        x = mx.zeros(shp)
    elif leaf == "A_log":
        x = mx.random.normal(shp) * 0.1
    else:
        x = mx.random.normal(shp) * 0.02
    return x.astype(dt)


def tiny_shape(
    key: str, shape: list[int], real_experts: int, experts: int
) -> list[int]:
    """The routed-expert axis of an expert-stacked tensor or a router shrinks to the tiny expert count; everything else keeps its real shape."""
    if (
        real_experts
        and experts != real_experts
        and any(
            t in key
            for t in ("switch_mlp", ".gate.", "e_score_correction_bias", ".experts.")
        )
    ):
        # the expert axis is axis 0 (stacked experts, router rows); a later dim equal to the expert count (a packed width) stays
        return [
            experts if i == 0 and d == real_experts else d for i, d in enumerate(shape)
        ]
    return list(shape)


_NGRAM_SHARD = re.compile(r"ngram_embedding\.shards\.(\d+)\.")


def _beyond_ngram_parts(key: str, parts: int | None) -> bool:
    """True for an n-gram table shard a smaller ``split_ngram_parts`` no longer has."""
    m = _NGRAM_SHARD.search(key)
    return bool(parts and m and int(m.group(1)) >= int(parts))


def narrow_headers(
    headers: dict[str, tuple[str, list[int]]], spec: dict, group_of
) -> dict[str, list[int]]:
    """Shapes after shrinking the hidden width (``spec``: ``hidden = [real, tiny]``, ``ngram_rows``, ``wide`` and ``skip_in`` key parts).

    An axis of the real hidden width becomes the tiny one and of four times it (the hyper-connection stream) four times the tiny one. A
    quantized module's last axis (packed words, scales, biases) shrinks by the same ratio only when the module reads the hidden stream:
    its input features, the scales' width times the group size, equal the real hidden (or four times it); a ``skip_in`` key part (the
    PLE projections read their own table width) keeps its input. An n-gram table shard keeps its width and takes ``ngram_rows`` rows."""
    real, tiny = spec["hidden"]
    ratio = real // tiny

    def axis(d: int, wide: bool) -> int:
        return tiny if d == real else 4 * tiny if wide and d == 4 * real else d

    out: dict[str, list[int]] = {}
    for key, (_dtype, shape) in headers.items():
        if "ngram_embedding.shards" in key and spec.get("ngram_rows"):
            out[key] = [spec["ngram_rows"], *shape[1:]]
            continue
        module, _, leaf = key.rpartition(".")
        wide = any(part in key for part in spec.get("wide", ()))
        scales = headers.get(module + ".scales")
        if leaf in ("weight", "scales", "biases") and scales is not None:
            in_features = scales[1][-1] * group_of(module)
            reads_hidden = (
                in_features == real or (wide and in_features == 4 * real)
            ) and not any(part in key for part in spec.get("skip_in", ()))
            new = [axis(d, wide) for d in shape[:-1]]
            new.append(shape[-1] // ratio if reads_hidden else shape[-1])
            out[key] = new
        else:
            out[key] = [axis(d, wide) for d in shape]
    return out


def build_from_header(profile: dict, out: Path, *, seed: int = SEED) -> dict:
    """A tiny checkpoint synthesized from the real safetensors header: every kept tensor has the real key, dtype and rank, so the layout is
    exact by construction and the engine's own ``sanitize`` runs on it (families whose classes fuse projections at load and cannot be saved
    back from a built module: GLM-5.3, DeepSeek-V4)."""
    src = Path(profile["source"])
    real_cfg = json.loads((src / "config.json").read_text())
    cfg = tiny_config(real_cfg, profile)
    layers = int(profile["text"]["num_hidden_layers"])
    blocks = int((profile.get("vision") or {}).get("depth", 10**9))
    real_n = int(
        _text(real_cfg).get("n_routed_experts")
        or _text(real_cfg).get("num_experts")
        or 0
    )
    n = int(_text(cfg).get("n_routed_experts") or _text(cfg).get("num_experts") or 0)
    ignore = tuple(profile.get("ignore", ()))
    weights = {}
    headers = read_headers(src)
    kept = {
        k: (dt, tiny_shape(k, shape, real_n, n))
        for k, (dt, shape) in headers.items()
        if not k.startswith(ignore)
        and normalize_key(k, layers, blocks) is not None
        and not _beyond_ngram_parts(k, _text(cfg).get("split_ngram_parts"))
    }
    shapes = {k: v[1] for k, v in kept.items()}
    if profile.get("narrow"):
        quant = real_cfg.get("quantization") or {}

        def group_of(module: str) -> int:
            entry = quant.get(module)
            return int(
                (entry if isinstance(entry, dict) else quant).get("group_size", 64)
            )

        shapes = narrow_headers(kept, profile["narrow"], group_of)
    for i, k in enumerate(sorted(kept)):
        weights[k] = synth_tensor(k, kept[k][0], shapes[k], n, seed + i)
    if profile.get("ple_constants"):
        _fill_ple_constants(weights, cfg)
    _sharpen(weights, profile)
    return _write(profile, cfg, weights, out)


def _fill_ple_constants(weights: dict, cfg: dict) -> None:
    """Overwrite the PLE hash constants (multipliers, per-head vocab sizes and offsets) with the values the engine's config gate rebuilds
    from the tiny config: random words there fail the gate, and the table shards are indexed by them."""
    import mlx.core as mx

    from yunshu_engine.arch.qwen4.config_gate import _PLE_KEY, expected_ple_constants

    text = _text(cfg)
    ids = sorted(set(text.get("ple_layer_ids") or ()))
    for key in sorted(weights):
        m = _PLE_KEY.search(key)
        if not m or int(m.group(1)) + 1 not in ids:
            continue
        want = expected_ple_constants(text, ids.index(int(m.group(1)) + 1))[m.group(2)]
        if weights[key].size != len(want):
            raise ValueError(
                f"{key}: {weights[key].size} entries, the config gate expects {len(want)}"
            )
        weights[key] = (
            mx.array(want).astype(weights[key].dtype).reshape(weights[key].shape)
        )


def fetch_header_source(profile: dict, dest: Path) -> None:
    """Fetch metadata and safetensors headers, never the weight payload, from a pinned Hub revision."""
    from huggingface_hub import HfApi, hf_hub_url, snapshot_download
    from huggingface_hub.utils import get_session

    repo, revision = profile["hf_repo"], profile["revision"]
    files = HfApi().list_repo_files(repo, revision=revision, token=False)
    shards = sorted(f for f in files if f.endswith(".safetensors") and "/" not in f)
    if not shards:
        raise ValueError(f"{repo}@{revision}: no root safetensors shards")
    snapshot_download(
        repo,
        revision=revision,
        token=False,
        local_dir=dest,
        allow_patterns=["*.json", "*.model", "*.txt", "*.jinja", "*.py", "*.tiktoken"],
    )
    session = get_session()
    for shard in shards:
        url = hf_hub_url(repo, shard, revision=revision)

        def read_range(end: int) -> bytes:
            with session.stream(
                "GET", url, headers={"Range": f"bytes=0-{end}"}, timeout=60
            ) as response:
                response.raise_for_status()
                if response.status_code != 206:
                    raise ValueError(f"Hub did not honor Range for {shard}")
                data = bytearray()
                for chunk in response.iter_bytes():
                    data.extend(chunk)
                    if len(data) > end + 1:
                        raise ValueError(f"oversized range response for {shard}")
                if len(data) != end + 1:
                    raise ValueError(f"truncated header for {shard}")
                return bytes(data)

        prefix = read_range(7)
        size = struct.unpack("<Q", prefix)[0]
        if size > 100 * 2**20:
            raise ValueError(
                f"unreasonable safetensors header size for {shard}: {size}"
            )
        header = read_range(7 + size)
        json.loads(header[8:])  # reject a corrupt or non-safetensors response
        (dest / shard).write_bytes(header)


def scratch_root() -> Path:
    """Where a Hub-fetched header source is staged (deleted after the build); on the external disk, never the internal one."""
    return paths.MODELS_SECONDARY.parent / "tmp" / "tiny-src"


def build(arch: str, out: Path | None = None) -> dict:
    if arch not in arch_names():
        raise SystemExit(
            f"unknown architecture {arch!r}; known: {', '.join(arch_names())}"
        )
    out = out or (TINY_ROOT / arch)
    mods = discovered()
    if arch in mods:
        return cast("dict[str, Any]", mods[arch].build(mods[arch].PROFILE, out))
    prof = PROFILES[arch]
    builder = {
        "vlm": build_quantized_vlm,
        "text": build_text_lm,
        "header": build_from_header,
    }[prof.get("builder", "vlm")]
    if Path(prof["source"]).is_dir():
        return builder(prof, out)
    if not prof.get("hf_repo") or not prof.get("revision"):
        raise FileNotFoundError(
            f"{arch}: source absent and no pinned Hub source configured"
        )
    scratch = scratch_root()
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{arch}-", dir=scratch) as tmp:
        fetch_header_source(prof, Path(tmp))
        label = f"hf://{prof['hf_repo']}@{prof['revision']}"
        return builder({**prof, "source": tmp, "source_label": label}, out)


def resolve(alias: str) -> Path:
    """``tiny://flashnext`` -> the directory of the generated checkpoint."""
    if not alias.startswith("tiny://"):
        raise ValueError(f"{alias!r} is not a tiny:// alias")
    arch = alias[len("tiny://") :]
    p = TINY_ROOT / arch
    if not (p / "config.json").exists():
        raise FileNotFoundError(
            f"{alias}: not generated yet (python -m yunshu_verify.tinyckpt build {arch})"
        )
    return p


PLE_SHARD_RE = re.compile(
    r"^(.*\.ple\.ple_embedding\.ngram_embedding)\.shards\.(\d+)\.weight$"
)


def is_ple_shard_entry(key: str) -> bool:
    """A per-shard PLE quantization entry (``...ngram_embedding.shards.N``); the source config carries one per real shard."""
    return ".ple.ple_embedding.ngram_embedding.shard" in key


def build_ple_variants(src: Path, ref_out: Path, fp8_out: Path) -> dict:
    """Two variants of a tiny Flash-Next, identical except for the n-gram (PLE) table, from ``src`` (never modified):

    * ``ref_out``: every PLE shard dequantized to bf16 (``shards.N.weight``, no scales/biases) and the PLE quantization entries dropped.
    * ``fp8_out``: the same table in the official FP8 layout (``shard_N.weight`` uint8 E4M3 bytes plus one bf16 ``weight_scale`` per table,
      scale = max |value| / 448 over the layer's shards), so mlx-vlm's FP8 conversion must recover the bf16 table up to FP8 rounding.

    Both keep every other tensor byte-identical. Needs MLX (dequantize, to_fp8): run through gpuq."""
    import mlx.core as mx

    cfg = json.loads((src / "config.json").read_text())
    quant = dict(cfg.get("quantization") or cfg.get("quantization_config") or {})
    weights = cast("dict[str, Any]", mx.load(str(src / "model.safetensors")))
    shards: list[str] = sorted(
        (k for k in weights if PLE_SHARD_RE.match(k)),
        key=lambda k: (
            cast(re.Match[str], PLE_SHARD_RE.match(k)).group(1),
            int(cast(re.Match[str], PLE_SHARD_RE.match(k)).group(2)),
        ),
    )
    if not shards:
        raise SystemExit(f"{src}: no PLE shards (shards.N.weight)")
    dequant = {}
    for key in shards:
        prefix = key[: -len(".weight")]
        entry = quant.get(prefix)
        if not isinstance(entry, dict) or int(entry.get("bits", 0)) != 4:
            raise SystemExit(
                f"{prefix}: expected a 4-bit quantization entry, got {entry!r}"
            )
        table = mx.dequantize(
            weights[key],
            weights[f"{prefix}.scales"],
            weights[f"{prefix}.biases"],
            group_size=int(entry["group_size"]),
            bits=4,
        ).astype(mx.bfloat16)
        dequant[key] = table
    table_prefixes = {s[: -len(".weight")] for s in shards}
    ref = {
        k: v for k, v in weights.items() if k.rsplit(".", 1)[0] not in table_prefixes
    }
    for key in shards:
        ref[key] = dequant[key]
    fp8 = {k: v for k, v in ref.items() if k not in shards}
    # FP8 variant: the bf16 shards become shard_N.weight bytes; one scale per table (layer)
    layers: dict[str, list[str]] = {}
    for key in shards:
        m = cast(re.Match[str], PLE_SHARD_RE.match(key))
        layers.setdefault(m.group(1), []).append(key)
    for table_prefix, keys in layers.items():
        peak = max(
            float(cast(float, mx.max(mx.abs(dequant[k].astype(mx.float32))).item()))
            for k in keys
        )
        scale = mx.array(peak / 448.0, dtype=mx.float32).astype(mx.bfloat16)
        s = float(cast(float, scale.astype(mx.float32).item()))
        for key in keys:
            m = cast(re.Match[str], PLE_SHARD_RE.match(key))
            bits = mx.to_fp8(dequant[key].astype(mx.float32) / s)
            fp8[f"{table_prefix}.shard_{m.group(2)}.weight"] = bits.astype(mx.uint8)
        fp8[f"{table_prefix}.weight_scale"] = scale
    ple_quant_prefixes = {s[: -len(".weight")] for s in shards}

    def write(out: Path, tensors: dict, scheme: str | None) -> dict:
        import mlx.core as mx_

        out.mkdir(parents=True, exist_ok=True)
        mx_.eval(list(tensors.values()))
        mx_.save_safetensors(
            str(out / "model.safetensors"), tensors, metadata={"format": "mlx"}
        )
        (out / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {},
                    "weight_map": {k: "model.safetensors" for k in tensors},
                }
            )
        )
        c = copy.deepcopy(cfg)
        for holder in (c, _text(c)):
            for qkey in ("quantization", "quantization_config"):
                if isinstance(holder.get(qkey), dict):
                    holder[qkey] = {
                        k: v
                        for k, v in holder[qkey].items()
                        if k not in ple_quant_prefixes and not is_ple_shard_entry(k)
                    }
        if scheme:
            _text(c)["ple_quant_scheme"] = scheme
        (out / "config.json").write_text(json.dumps(c, indent=1))
        for f in src.iterdir():
            if (
                f.is_file()
                and f.suffix != ".safetensors"
                and f.name not in ("config.json", "model.safetensors.index.json")
            ):
                if f.stat().st_size < 64 * 2**20:
                    shutil.copy2(f, out / f.name)
        return {"tensors": len(tensors), "out": str(out)}

    report: dict[str, Any] = {
        "ref": write(ref_out, ref, None),
        "fp8": write(fp8_out, fp8, "fp8"),
    }
    report["table_layers"] = sorted(layers)
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="tinyckpt")
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="generate a tiny checkpoint")
    b.add_argument("arch")
    b.add_argument("--out", type=Path)
    sub.add_parser("list", help="known architectures")
    pv = sub.add_parser(
        "ple-variants",
        help="bf16-table reference and FP8-table variant of the tiny flashnext (MLX: run via gpuq)",
    )
    pv.add_argument("--src", type=Path, default=TINY_ROOT / "flashnext")
    pv.add_argument("--ref-out", type=Path, default=TINY_ROOT / "flashnext_pleb16")
    pv.add_argument("--fp8-out", type=Path, default=TINY_ROOT / "flashnext_pleq8")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        print("\n".join(arch_names()))
        return 0
    if a.cmd == "ple-variants":
        print(json.dumps(build_ple_variants(a.src, a.ref_out, a.fp8_out)), flush=True)
        return 0
    rep = build(a.arch, a.out)
    print(json.dumps({k: rep[k] for k in ("tensors", "bytes")}), flush=True)
    for d in rep["diffs"]:
        print("DIFF", d)
    return 1 if rep["diffs"] else 0


if __name__ == "__main__":
    sys.exit(main())
