"""Align a checkpoint's tensor names with the model class after a lenient (strict=False) load.

A lenient load silently drops every tensor whose name the model class does not know. For Gemma-4
that is right (vestigial k/v of KV-shared layers). For embedding checkpoints exported from the
bare backbone (Qwen3-Embedding: ``embed_tokens.weight`` / ``layers.N...`` / ``norm.weight``, no
``model.`` prefix) it dropped ALL 310 tensors and served a randomly initialised network. The
helpers here are pure (name sets only) so the policy is unit-tested on CPU.
"""

from __future__ import annotations

import contextlib
import re
from collections.abc import Iterable, Mapping
from typing import Any

from .arch import registry
from .arch.manifest import CheckpointAliases


def extras_only(ckpt_keys: Iterable[str], model_keys: Iterable[str]) -> None:
    """Raise ValueError when some model parameter has no checkpoint tensor; extra tensors are fine."""
    missing = sorted(set(model_keys) - set(ckpt_keys))
    if missing:
        raise ValueError(
            f"checkpoint does not cover {len(missing)} model parameters "
            f"(e.g. {missing[:3]}); refusing a lenient load that would leave them random"
        )


@contextlib.contextmanager
def lenient_extras_load():
    """Scoped: a strict ``load_weights`` that fails only because the checkpoint carries tensors
    the model does not use (an embedded drafter's mtp.*, vestigial weights) retries leniently.
    A checkpoint that leaves any model parameter uncovered still fails: a lenient retry there
    would serve randomly initialised weights."""
    import mlx.nn as nn
    from mlx.utils import tree_flatten

    orig = nn.Module.load_weights

    def _lw(self, file_or_weights, strict=True):
        try:
            return orig(self, file_or_weights, strict=strict)
        except ValueError:
            if not strict or not isinstance(file_or_weights, list):
                raise
            extras_only(
                (k for k, _ in file_or_weights),
                (k for k, _ in tree_flatten(self.parameters())),
            )
            return orig(self, file_or_weights, strict=False)

    nn.Module.load_weights = _lw
    try:
        yield
    finally:
        nn.Module.load_weights = orig


def checkpoint_aliases_for(model_type: str) -> CheckpointAliases | None:
    """The alias rules the arch serving ``model_type`` declares for it (None when none)."""
    name = registry.resolve(model_type)
    if name is None:
        return None
    return getattr(registry.load(name), "CHECKPOINT_ALIASES", {}).get(model_type)


def apply_checkpoint_aliases(
    aliases: CheckpointAliases, weights: Mapping[str, Any]
) -> dict:
    """Rewrite every tensor name through the ordered rules; raise when two names collide.

    Pure key work: values pass through untouched. Identity when no rule matches.
    """
    compiled = [(re.compile(pattern), repl) for pattern, repl in aliases.rules]
    out: dict[str, Any] = {}
    for key, value in weights.items():
        new = key
        for pattern, repl in compiled:
            new = pattern.sub(repl, new)
        if new in out:
            raise ValueError(f"checkpoint alias collision on {new!r}")
        out[new] = value
    return out


_BACKBONE_ROOTS = ("embed_tokens.", "layers.", "norm.")


def bare_backbone(weights: Mapping[str, Any]) -> dict | None:
    """A checkpoint exported from the bare decoder backbone (sentence-transformers embedders such as Qwen3-Embedding:
    ``embed_tokens.weight`` / ``layers.N...`` / ``norm.weight``, no ``model.`` prefix) renamed to the causal-LM layout
    the model classes load; None when some tensor sits outside the backbone (an ordinary checkpoint)."""
    if not weights or not all(k.startswith(_BACKBONE_ROOTS) for k in weights):
        return None
    return {"model." + k: v for k, v in weights.items()}


def checkpoint_key_remaps(config: Mapping[str, Any] | None, weights: dict) -> dict:
    """Apply the declared checkpoint aliases for the config's model_type (identity when none), after renaming a
    bare-backbone checkpoint to the causal-LM layout (the strict load otherwise misses every tensor)."""
    weights = bare_backbone(weights) or weights
    if not config:
        return weights
    model_type = config.get("model_type")
    text = config.get("text_config")
    if model_type is None and isinstance(text, Mapping):
        model_type = text.get("model_type")
    if not model_type:
        return weights
    aliases = checkpoint_aliases_for(model_type)
    return weights if aliases is None else apply_checkpoint_aliases(aliases, weights)
