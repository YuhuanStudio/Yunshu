"""One place that knows which ``model_type`` values are the Qwen3.8-Flash-Next (Qwen4) architecture.

The preview checkpoints ship as ``qwen4_exp`` with the upstream module of the same name. The official
release may rename both. To support a new name, append it to ``QWEN4_MODEL_TYPES`` below (one line);
every gate (MTP/spec, PLE, fused kernels) and every patch target follows. The upstream module is
expected to be named after the model type; a type whose module does not import is skipped.

Class names inside the module (``Qwen4Exp*``) are still upstream's and are looked up by name.
"""

from __future__ import annotations

import importlib
import sys
from collections.abc import Mapping
from types import ModuleType
from typing import Any

from yunshu_engine.kernels import gdn_flavor

# qwen4_exp: the preview checkpoints (Qwen3.8-Flash-Next); qwen4_moe: the official Qwen4-35B-A3B release.
PREVIEW_MODEL_TYPE = "qwen4_exp"
QWEN4_MODEL_TYPES: tuple[str, ...] = (PREVIEW_MODEL_TYPE, "qwen4_moe")

# model_type -> the mlx-vlm package that implements it (a type missing here is served by the package of its own name).
# The official release is the same architecture as the preview; mlx-vlm ships no qwen4_moe package.
QWEN4_MODULE_OF_TYPE: dict[str, str] = {"qwen4_moe": "qwen4_exp"}


# How the DFlash drafter trained for a target family reads the target's hyper-connected layer outputs (the drafter's
# ``target_layer_ids``): "stream_mean" is the mean of the layer's HC streams (the preview's drafters); "next_layer_mix" is the mix the
# NEXT layer's mixer reads at that id (RadixArk's Qwen4-35B-A3B drafter, as its SGLang capture records it; Splash declares it as
# draftReadsNextMix). The drafter's config does not state it, so the target family does.
DRAFT_HIDDEN_REDUCTION: dict[str, str] = {"qwen4_moe": "next_layer_mix"}
DEFAULT_DRAFT_HIDDEN_REDUCTION = "stream_mean"


def draft_hidden_reduction(config: Mapping[str, Any] | None) -> str:
    """The target-hidden reduction the family's drafter was trained with (see ``DRAFT_HIDDEN_REDUCTION``)."""
    model_type = (config or {}).get("model_type")
    return (
        DRAFT_HIDDEN_REDUCTION.get(model_type, DEFAULT_DRAFT_HIDDEN_REDUCTION)
        if isinstance(model_type, str)
        else DEFAULT_DRAFT_HIDDEN_REDUCTION
    )


def module_of_type(model_type: str) -> str:
    """The mlx-vlm package name (under ``mlx_vlm.models``) that implements ``model_type``."""
    return QWEN4_MODULE_OF_TYPE.get(model_type, model_type)


_PREFIX = "mlx_vlm.models."


def is_qwen4_type(model_type: Any) -> bool:
    """A Qwen4 model_type, or its text sub-config's (mlx-vlm names the language model's config
    ``<type>_text``: the Flash-Next checkpoint's text_config.model_type is ``qwen4_exp_text``)."""
    if not isinstance(model_type, str):
        return False
    base = model_type[: -len("_text")] if model_type.endswith("_text") else model_type
    return base in QWEN4_MODEL_TYPES


def is_qwen4_exact_type(model_type: Any) -> bool:
    """Exact registry match, no ``_text`` fold: for a top-level config ``model_type``."""
    return isinstance(model_type, str) and model_type in QWEN4_MODEL_TYPES


def is_qwen4_family(config: Mapping[str, Any] | None) -> bool:
    """True when ``config`` (or its ``text_config``) names a Qwen4 model_type."""
    if not config:
        return False
    if is_qwen4_type(config.get("model_type")):
        return True
    text = config.get("text_config")
    return isinstance(text, Mapping) and is_qwen4_type(text.get("model_type"))


# The class names a Qwen4 checkpoint's ``architectures`` start with (``Qwen4ExpForConditionalGeneration``, the official
# release's ``Qwen4MoeForConditionalGeneration``); mlx-vlm's own classes are all ``Qwen4Exp*``.
QWEN4_CLASS_PREFIXES: tuple[str, ...] = ("Qwen4Exp", "Qwen4Moe")
QWEN4_CLASS_PREFIX = "Qwen4Exp"


def unregistered_qwen4_type(config: Mapping[str, Any] | None) -> str | None:
    """The model_type to add to ``QWEN4_MODEL_TYPES`` when ``config`` is a Qwen4-Exp checkpoint the registry does not name.

    Detected by the ``architectures`` class name (``Qwen4Exp*``), with the ``_text`` fold applied to ``model_type``. None when the
    type is registered or the checkpoint is not a Qwen4-Exp architecture."""
    if not isinstance(config, Mapping):
        return None
    archs = config.get("architectures")
    if not isinstance(archs, (list, tuple)) or not any(
        isinstance(a, str) and a.startswith(QWEN4_CLASS_PREFIXES) for a in archs
    ):
        return None
    mt = config.get("model_type")
    if not isinstance(mt, str):
        text = config.get("text_config")
        mt = text.get("model_type") if isinstance(text, Mapping) else None
    if not isinstance(mt, str):
        return None
    base = mt[: -len("_text")] if mt.endswith("_text") else mt
    return None if base in QWEN4_MODEL_TYPES else base


def note_unregistered_qwen4(config: Mapping[str, Any] | None) -> str | None:
    """Count and warn (once per process, via the kernel-fallback channel) when a Qwen4-Exp checkpoint has an unregistered
    model_type: its MTP, PLE, QSA and fused gates would be skipped. Returns the model_type to add, or None."""
    from yunshu_engine import fallbacks

    name = unregistered_qwen4_type(config)
    if name is not None:
        fallbacks.record(
            "qwen4_unregistered_model_type",
            lambda: (
                f"checkpoint model_type {name!r} has Qwen4-Exp architectures but is not in QWEN4_MODEL_TYPES; "
                f"add {name!r} to python/yunshu_engine/arch/qwen4/family.py (one line). Until then its Qwen4 gates are skipped"
            ),
        )
    return name


def qwen4_module_names(sub: str = "language") -> tuple[str, ...]:
    """Dotted module names (``sub`` = submodule, "" for the package) for every type."""
    suffix = f".{sub}" if sub else ""
    return tuple(
        dict.fromkeys(
            f"{_PREFIX}{module_of_type(t)}{suffix}" for t in QWEN4_MODEL_TYPES
        )
    )


def is_qwen4_module_name(name: str, sub: str = "language") -> bool:
    return name in qwen4_module_names(sub)


def qwen4_model_modules(sub: str = "language") -> list[ModuleType]:
    """Importable modules for every type in the family; missing ones are skipped."""
    out: list[ModuleType] = []
    for name in qwen4_module_names(sub):
        try:
            out.append(importlib.import_module(name))
        except ImportError:
            continue
    return out


def qwen4_first_module(sub: str = "language") -> ModuleType | None:
    mods = qwen4_model_modules(sub)
    return mods[0] if mods else None


def loaded_qwen4_modules(sub: str = "language") -> list[ModuleType]:
    """Family modules already in ``sys.modules`` (never imports)."""
    return [m for n in qwen4_module_names(sub) if (m := sys.modules.get(n)) is not None]


def _own_class(module: ModuleType, suffix: str) -> Any:
    """The class defined in ``module`` (not an imported base) whose name ends with ``suffix``."""
    return next(
        (
            v
            for k, v in vars(module).items()
            if isinstance(v, type)
            and k.endswith(suffix)
            and v.__module__ == module.__name__
        ),
        None,
    )


def qwen4_drafter_classes() -> tuple[Any, Any]:
    """``(MTPConfig, MTPDraftModel)`` of the family's native MTP drafter.

    mlx-vlm names the package ``mlx_vlm.speculative.drafters.<type>_mtp`` with ``config`` and
    ``<type>_mtp`` submodules; the classes are the first ``*MTPConfig`` / ``*MTPDraftModel`` found.
    Raises a clear error when no type in the family has one."""
    tried: list[str] = []
    for t in dict.fromkeys(module_of_type(t) for t in QWEN4_MODEL_TYPES):
        pkg = f"mlx_vlm.speculative.drafters.{t}_mtp"
        try:
            cfg_mod = importlib.import_module(f"{pkg}.config")
            model_mod = importlib.import_module(f"{pkg}.{t}_mtp")
        except ImportError:
            tried.append(pkg)
            continue
        cfg = _own_class(cfg_mod, "MTPConfig")
        model = _own_class(model_mod, "MTPDraftModel")
        if cfg is not None and model is not None:
            return cfg, model
        tried.append(f"{pkg} (no *MTPConfig / *MTPDraftModel class)")
    raise ImportError(
        "no native Qwen4 MTP drafter module in mlx-vlm; tried " + ", ".join(tried)
    )


def register_gdn_flavor() -> None:
    """Tell the shared omlx kernels which GDN / verifier classes are Flash-Next's (idempotent)."""
    gdn_flavor.register_flavor(
        "qwen4",
        gdn_class="Qwen4ExpGatedDeltaNet",
        verifier_classes=("_Qwen4Verifier", "Qwen4ExpBatchInvariantForward"),
        module_names=qwen4_module_names,
    )


# also called by Qwen4Hooks.install_kernels, so the kernels never see it unregistered
register_gdn_flavor()
