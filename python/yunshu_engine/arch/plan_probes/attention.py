"""Attention probe table (MODM DESIGN section 2): one structure test per layer, first match wins.

Inputs are text-config keys and module attributes only. No model identity is read here: a family is recognised
by what its layers contain, never by its name. Every BlockChoice made here has split_invariant=False.
"""

from __future__ import annotations

from typing import Any

from yunshu_engine.arch.plan import BlockChoice
from yunshu_engine.blocks.stage_names import FUSED_QKV, OUT_PROJ, STAGE_NAMES, first_of

_PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj")
_ROPE_NAMES = (
    "rope",
    "rotary_emb",
)  # mlx-lm spells it rope, mlx-vlm Qwen3_5Attention rotary_emb


def _layer_type(cfg: dict[str, Any], index: int) -> str | None:
    types = cfg.get("layer_types") or []
    if 0 <= index < len(types):
        return str(types[index])
    return None


def _gated_query(module: Any) -> bool:
    """q_proj emits the query and an output gate (2 * heads * head_dim rows): structure, not a name."""
    heads = getattr(module, "num_attention_heads", None) or getattr(
        module, "n_heads", None
    )
    dim = getattr(module, "head_dim", None)
    rows = getattr(
        getattr(getattr(module, "q_proj", None), "weight", None), "shape", None
    )
    if not (heads and dim and rows):
        return False
    return int(rows[0]) == 2 * int(heads) * int(dim)


# the sparse-attention indexer is reported by the kv probe (see (a) in attention_kind), not a skipped stage
_KNOWN_CHILDREN = frozenset(
    (
        *_PROJECTIONS,
        *FUSED_QKV,
        "dense",
        "out_proj",
        "c_proj",
        *_ROPE_NAMES,
        "q_norm",
        "k_norm",
        "indexer",
    )
)


def _is_stage(value: Any) -> bool:
    """A sub-module (or a list / dict of them) or an array parameter: config dicts and scalars an attention keeps (rope_scaling ...) are not."""
    if isinstance(value, (list, tuple)):
        return any(_is_stage(v) for v in value)
    if isinstance(value, dict):
        return any(_is_stage(v) for v in value.values())
    return callable(getattr(value, "parameters", None)) or hasattr(value, "shape")


def _extra_stages(module: Any) -> list[str]:
    """Names of the module's own sub-modules and parameters beyond the projections, rope and q_norm / k_norm (structure read from the
    module; a module that cannot say returns nothing and keeps the old behaviour)."""
    children = getattr(module, "children", None)
    parameters = getattr(module, "parameters", None)
    if not callable(children) or not callable(parameters):
        return []
    try:
        names = [
            k
            for k, v in children().items()
            if k not in _KNOWN_CHILDREN and _is_stage(v)
        ]
        names += [
            k
            for k, v in parameters().items()
            if hasattr(v, "shape") and k not in _KNOWN_CHILDREN
        ]
        # a module with no parameters (a scale-free norm) is in neither tree: the module's own items hold it
        items = getattr(module, "items", None)
        if callable(items):
            names += [
                k
                for k, v in items()
                if k not in _KNOWN_CHILDREN and callable(getattr(v, "parameters", None))
            ]
    except Exception:  # noqa: BLE001 - a module that cannot be walked is not classified by this rule
        return []
    return sorted(set(names))


def attention_kind(module: Any, cfg: dict[str, Any], index: int) -> BlockChoice:
    # (a) cfg kv_lora_rank > 0 -> MLA. Sparse-indexer keys (index_topk, a module `indexer`) keep the same kind;
    # the kv probe reports the indexer, so the attention choice stays usable.
    if int(cfg.get("kv_lora_rank") or 0) > 0:
        return BlockChoice("mla_attention", unsupported="")
    # (b) GDN recurrence: cfg layer_types[index] == "linear_attention", or module conv1d + A_log.
    if _layer_type(cfg, index) == "linear_attention" or (
        hasattr(module, "conv1d") and hasattr(module, "A_log")
    ):
        return BlockChoice("gated_delta", unsupported="")
    # (c) sliding window: per-layer layer_types, else the module's own per-layer statement (``is_sliding``: mlx-lm gemma3 decides
    # (layer + 1) % pattern per layer, its args carry only the window and the pattern), else the config window when neither
    # names a layer type, else a module window.
    own = getattr(module, "is_sliding", None)
    if (
        _layer_type(cfg, index) == "sliding_attention"
        or own is True
        or (
            not isinstance(own, bool)
            and not cfg.get("layer_types")
            and int(cfg.get("sliding_window") or 0) > 0
        )
        or hasattr(module, "window_size")
    ):
        return BlockChoice("sliding_window_attention", unsupported="")
    # (c2) a layer that reads an earlier layer's keys and values: queries and output only, flagged by the module or by the
    # config's shared-layer count at the tail of the stack.
    if (
        module is not None
        and hasattr(module, "q_proj")
        and hasattr(module, "o_proj")
        and not hasattr(module, "k_proj")
        and not hasattr(module, "v_proj")
        and (
            bool(getattr(module, "is_kv_shared_layer", False))
            or int(cfg.get("num_kv_shared_layers") or 0) > 0
        )
    ):
        return BlockChoice("kv_shared_attention", unsupported="")
    # (d) no attention module at all, or one missing a projection / rope (names as dense.unsupported spells them).
    if module is None:
        return BlockChoice("other", unsupported="no attention module")
    # full-attention layers whose values are the raw keys have no v_proj
    k_eq_v = bool(getattr(module, "use_k_eq_v", False))
    # one projection of queries, keys and values
    fused = first_of(module, FUSED_QKV) is not None
    # o_proj, Phi's dense, LFM2's out_proj
    out_name = next(
        (n for n in OUT_PROJ if getattr(module, n, None) is not None), "o_proj"
    )
    dense_out = out_name != "o_proj"
    wanted = (out_name,) if fused else ("q_proj", "k_proj", "v_proj", out_name)
    missing = [
        name
        for name in wanted
        if not hasattr(module, name) and not (name == "v_proj" and k_eq_v)
    ]
    # absent, or None (global layers without rope)
    no_rope = not any(getattr(module, name, None) is not None for name in _ROPE_NAMES)
    if missing:
        return BlockChoice(
            "other",
            unsupported=f"attention lacks {', '.join([*missing, *(['rope'] if no_rope else [])])}",
        )
    # (e) attention sinks: the plain and QK-norm blocks do not pass them, the staged block does (its ``sinks`` stage, the scale named scale or sm_scale)
    if hasattr(module, "sinks") and not any(
        getattr(module, n, None) is not None for n in ("scale", "sm_scale")
    ):
        return BlockChoice("other", unsupported="attention has sinks")
    if hasattr(module, "sinks"):
        return BlockChoice("staged_gqa", unsupported="")
    # (e2) the plain and QK-norm blocks compute projections, rope (norms before it) and attention; any other sub-module or own parameter
    # is a stage they would skip (a temperature, a router, ...): the model's own forward. The stages ``staged_gqa`` computes (output gate,
    # norms after rope, a norm over the merged heads) and a module without rope are its own kind.
    extra = _extra_stages(module)
    unknown = [name for name in extra if name not in STAGE_NAMES]
    if unknown:
        return BlockChoice(
            "other",
            unsupported=f"attention has {', '.join(unknown)} which no block computes",
        )
    if (
        no_rope
        or fused
        or dense_out
        or any(name not in _KNOWN_CHILDREN for name in extra)
    ):
        return BlockChoice("staged_gqa", unsupported="")
    if hasattr(module, "q_norm") and hasattr(module, "k_norm"):
        if _gated_query(module):
            return BlockChoice("gated_qk_norm_gqa", unsupported="")
        return BlockChoice("qk_norm_gqa", unsupported="")
    return BlockChoice("plain_gqa", unsupported="")
