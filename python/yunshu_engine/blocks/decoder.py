"""The one decoder walk the plan, the dense layer, the bind point and the attention patcher share (stdlib only)."""

from __future__ import annotations

from typing import Any


def decoder_parts(lm: Any) -> tuple[Any, Any]:
    """(decoder body, the module that owns ``lm_head`` or None): ``lm`` is an mlx-lm ``Model`` (body in ``.model``),
    possibly wrapped by ``TextLM`` (whose ``.model`` is that ``Model``). The one walk the dense layer and the plan share."""
    top = lm
    if hasattr(top, "model") and hasattr(top.model, "model"):
        top = top.model
    return getattr(top, "model", top), top


def decoder_layers(lm: Any) -> list:
    """The decoder layers of ``lm`` (empty when the object has no decoder body)."""
    return list(getattr(decoder_parts(lm)[0], "layers", None) or ())
