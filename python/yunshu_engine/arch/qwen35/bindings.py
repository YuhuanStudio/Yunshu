"""A language model's own verifier and helper namespace (no upstream singleton writes)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from yunshu_engine.blocks import owned


class Helpers(SimpleNamespace):
    """A weak-referenceable namespace, so undo records cannot retain a model's helpers."""


def prepare(lm: Any) -> Any:
    existing = getattr(lm, "_yunshu_verifier", None)
    if existing is not None:
        return existing
    from mlx_vlm.models.qwen3_5 import language

    verifier = type(language._EXACT_SPECULATIVE_VERIFIER)()
    owned.instance_class(verifier)
    helpers = Helpers(**vars(language))
    # A static method matches upstream's helper lookup; no extra Python call.
    type(verifier)._helpers = staticmethod(lambda: helpers)
    object.__setattr__(lm, "_yunshu_verifier", verifier)
    object.__setattr__(lm, "_yunshu_verify_helpers", helpers)
    owned.bind_globals(lm, {"_EXACT_SPECULATIVE_VERIFIER": verifier})
    return verifier


def gdn_prework_originals(verifier: Any) -> tuple[Any, Any, Any]:
    """The original GDN call with this model's helpers, plus its verifier call."""
    helpers = verifier._helpers()
    original = owned.function_globals(
        helpers.Qwen3_5GatedDeltaNet.__call__, {}, namespace=vars(helpers)
    )
    return helpers, original, type(verifier)._gated_delta


def bind_gdn_prework(
    model: Any, verifier: Any, decode: Any, verify: Any, patches: Any
) -> None:
    """Install either GDN plan on this model's blocks and private verifier."""
    cls = verifier._helpers().Qwen3_5GatedDeltaNet
    for _, module in model.named_modules():
        if issubclass(owned.base_class(type(module)), cls):
            patches.bind(module, "__call__", decode)
    patches.setattr(model, "_yunshu_gdn_prework", True)
    patches.setattr(type(verifier), "_gated_delta", verify)
