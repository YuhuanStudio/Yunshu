"""Which storage layout a Qwen4-Exp n-gram (PLE) table ships in, from tensor names, dtypes and shapes alone (no MLX).

Layouts:

* ``none``: the pack has no PLE table.
* ``bf16``: ``...ngram_embedding.shards.N.weight`` in bf16 (an ordinary weight).
* ``affine``: ``...shards.N.{weight,scales,biases}`` (4-bit affine, the mlx-community packs).
* ``fp8``: the official FP8 layout, ``...ngram_embedding.shard_N.weight`` as uint8 FP8 (E4M3) bytes plus
  ONE scalar ``...ngram_embedding.weight_scale`` shared by every shard of the table (llama.cpp requires numel 1
  too). mlx-vlm's ``convert_qwen4_exp_fp8_weights`` dequantizes it to bf16 (``mx.from_fp8(...) * scale``) inside
  ``sanitize``, so the memory path is already correct.

Declared keys:

* ``ple_quant_scheme`` is read from the top level, ``text_config`` and ``quantization_config`` (the official
  FP8 pack puts it in ``quantization_config`` as ``"fp8_pertensor"``). Conflicting declarations, and any value
  this build does not know, raise, naming the value. A known scheme must agree with the tensors.
* ``ple_embedding_dtype`` (text_config) is a hint only: it never changes the layout or raises.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from typing import Any, cast

NONE, BF16, AFFINE, FP8 = "none", "bf16", "affine", "fp8"

_FP8_SHARD = re.compile(r"\.ple\.ple_embedding\.ngram_embedding\.shard_\d+\.weight$")
_SHARD = re.compile(
    r"\.ple\.ple_embedding\.ngram_embedding\.shards\.\d+\.(weight|scales|biases)$"
)
_SCALE_SUFFIX = ".ple.ple_embedding.ngram_embedding.weight_scale"
_LAYER_PREFIX = re.compile(r"^(.*\.ple\.ple_embedding\.ngram_embedding)\.")

# declared ple_quant_scheme spelling -> layout
SCHEMES = {
    "fp8": FP8,
    "fp8_e4m3": FP8,
    "fp8_pertensor": FP8,
    "bf16": BF16,
    "bfloat16": BF16,
    "affine": AFFINE,
    "affine4": AFFINE,
}


def dtype_name(value: Any) -> str:
    """Normalized dtype name: ``mlx.core.uint8`` / ``U8`` / ``uint8`` -> ``uint8``; safetensors names map too."""
    name = str(value).lower().replace("mlx.core.", "").strip()
    return {
        "u8": "uint8",
        "u32": "uint32",
        "bf16": "bfloat16",
        "f8_e4m3": "float8_e4m3",
        "f8_e4m3fn": "float8_e4m3",
    }.get(name, name)


def _mapping(value: Any) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def declared_scheme(config: Mapping) -> str | None:
    """The one ``ple_quant_scheme`` the config declares (lower-cased), or None.

    Read from the top level, ``text_config`` and ``quantization_config`` (top level and under ``text_config``).
    Two different declared values raise: the config contradicts itself."""
    text = _mapping(config.get("text_config"))
    sources = (
        config,
        text,
        _mapping(config.get("quantization_config")),
        _mapping(text.get("quantization_config")),
    )
    found = {
        str(src["ple_quant_scheme"]).strip().lower()
        for src in sources
        if src.get("ple_quant_scheme") is not None
    }
    if len(found) > 1:
        raise ValueError(f"conflicting ple_quant_scheme declarations: {sorted(found)}")
    return found.pop() if found else None


def fp8_table_layers(keys) -> set[str]:
    """Layer prefixes (``language_model.model.layers.N.ple.ple_embedding.ngram_embedding``) of FP8 shard tensors."""
    out = set()
    for key in keys:
        if _FP8_SHARD.search(key):
            out.add(cast(re.Match[str], _LAYER_PREFIX.match(key)).group(1))
    return out


def detect(
    dtypes: Mapping[str, Any],
    config: Mapping | None = None,
    shapes: Mapping[str, Sequence[int]] | None = None,
) -> str:
    """The PLE layout of a checkpoint. ``dtypes`` maps every tensor name to its dtype (any spelling); ``shapes``
    (optional) maps names to shapes and enables the scalar-scale check.

    Raises ``ValueError`` for layouts this build cannot read exactly: uint8 or FP8 bytes under ``shards.N``
    names, FP8 shards without their ``weight_scale``, a non-scalar FP8 scale, non-uint8 FP8 shards, mixed
    layouts in one table, an unknown ``ple_quant_scheme`` (always, even without a table), and a known scheme
    that disagrees with the tensors.
    """
    config = config or {}
    declared = declared_scheme(config)
    if declared is not None and declared not in SCHEMES:
        raise ValueError(
            f"unknown ple_quant_scheme {declared!r}; this build knows {sorted(SCHEMES)}"
        )
    fp8_keys = [k for k in dtypes if _FP8_SHARD.search(k)]
    shard_keys = [k for k in dtypes if _SHARD.search(k)]
    layout = NONE
    if fp8_keys:
        for key in fp8_keys:
            if dtype_name(dtypes[key]) != "uint8":
                raise ValueError(
                    f"{key}: FP8 PLE shards must be stored as uint8 bytes, got {dtype_name(dtypes[key])}"
                )
        layers = fp8_table_layers(fp8_keys)
        scale_keys = {
            k: k[: -len(".weight_scale")] for k in dtypes if k.endswith(_SCALE_SUFFIX)
        }
        missing = sorted(layers - set(scale_keys.values()))
        if missing:
            raise ValueError(f"FP8 PLE shards without a weight_scale: {missing[0]}")
        if shapes is not None:
            for key in scale_keys:
                numel = math.prod(shapes.get(key, ()))
                if numel != 1:
                    raise ValueError(
                        f"{key}: the FP8 PLE weight_scale must be one scalar shared by the table, got shape "
                        f"{list(shapes.get(key, ()))}"
                    )
        if shard_keys:
            raise ValueError(
                "PLE table mixes FP8 shard_N tensors with shards.N tensors"
            )
        layout = FP8
    elif shard_keys:
        for key in shard_keys:
            if key.endswith(".weight") and dtype_name(dtypes[key]) in (
                "uint8",
                "float8_e4m3",
            ):
                raise ValueError(
                    f"{key}: uint8/FP8 PLE data under shards.N names is not a supported layout"
                )
        has_scales = any(k.endswith(".scales") for k in shard_keys)
        packed = any(
            k.endswith(".weight") and dtype_name(dtypes[k]) == "uint32"
            for k in shard_keys
        )
        layout = AFFINE if has_scales or packed else BF16
    if declared is not None and layout != NONE and SCHEMES[declared] != layout:
        raise ValueError(
            f"ple_quant_scheme {declared!r} but the PLE tensors are {layout}"
        )
    return layout


def is_fp8_key(key: str) -> bool:
    """A PLE FP8 shard name (before sanitize), used to recognize FP8 tables."""
    return bool(_FP8_SHARD.search(key))
