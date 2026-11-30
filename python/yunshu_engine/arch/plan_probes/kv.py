"""KV-kind probe (MODM DESIGN section 2): derives a layer's KV block from its attention kind.

Stdlib only; no mlx import. Inputs are the text-config dict and the attention module's
attributes only. The probe never reads ``model_type``.
"""

from __future__ import annotations

from typing import Any

from yunshu_engine.arch.plan import BlockChoice

_ATTENTION_TO_KV = {
    "plain_gqa": "slot_ragged",
    "qk_norm_gqa": "slot_ragged",
    "staged_gqa": "slot_ragged",
    "gated_qk_norm_gqa": "slot_ragged",
    "sliding_window_attention": "rotating_window",
    "gated_delta": "recurrent_state",
    "kv_shared_attention": "kv_shared",
}


def _compress_ratio(cfg: dict[str, Any], index: int) -> int:
    ratios = cfg.get("compress_ratios") or []
    if 0 <= index < len(ratios):
        return int(ratios[index] or 0)
    return 0


def kv_kind(
    attention: BlockChoice, module: Any, cfg: dict[str, Any], index: int
) -> BlockChoice:
    """Return the KV block for layer ``index``. An unsupported attention carries its reason."""
    if attention.kind == "other":
        return BlockChoice("other", unsupported=attention.unsupported)
    if attention.kind == "gated_delta":
        return BlockChoice("recurrent_state")
    if _compress_ratio(cfg, index) > 0:
        return BlockChoice("compressed")
    if attention.kind == "mla_attention":
        indexed = int(cfg.get("index_topk") or 0) > 0 or hasattr(module, "indexer")
        return BlockChoice("mla_latent_indexed" if indexed else "mla_latent")
    kind = _ATTENTION_TO_KV.get(attention.kind)
    if kind is None:
        return BlockChoice(
            "other", unsupported=f"no KV kind for attention {attention.kind!r}"
        )
    return BlockChoice(kind)
