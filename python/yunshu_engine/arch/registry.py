"""Lazy architecture registry: config ``model_type`` (and ``architectures`` pair) -> arch package.

Entries name a package; it is imported only when asked for (``load``). ``resolve`` is a pure table lookup with
the alias rules: the exact ``model_type``, a ``(model_type, architecture)`` pair, a ``_text`` suffix. A model
type no entry claims resolves to ``None`` (the caller falls back to the structural probe / generic).
"""

from __future__ import annotations

import functools
import importlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, cast

from .manifest import ApcCapacity, Family, Feature, LoadHooks, Traits

if TYPE_CHECKING:
    from .adapter import FamilyAdapter


def _qwen4_types() -> tuple[str, ...]:
    from yunshu_engine.arch.qwen4 import (
        family,
    )  # lazy: the registry imports no arch package

    return family.QWEN4_MODEL_TYPES


@dataclass(frozen=True)
class ArchEntry:
    name: str  # arch package name under yunshu_engine.arch
    model_types: (
        tuple[str, ...] | Callable[[], tuple[str, ...]]
    ) = ()  # model_types this arch serves (live)
    pairs: tuple[tuple[str, str], ...] = ()  # (model_type, architectures[0]) overrides


# Order matters only for pairs (checked first). generic is the fallback; it also serves the families it declares
# checkpoint aliases for (glm5_next), which it runs through its own upstream forward.
ENTRIES: tuple[ArchEntry, ...] = (
    # fish_thinker: the Qwen3.5-MoE layers behind an audio tower (arch/fish_omni holds that wrapper)
    # minicpmo5_5: the same layers behind MiniCPM-V 4.7's eyes and an audio encoder (arch/minicpm_o)
    ArchEntry(
        "qwen35",
        ("qwen3_5", "qwen3_6", "qwen3_5_moe", "fish_thinker", "minicpmo5_5"),
    ),
    ArchEntry("qwen4", _qwen4_types),
    ArchEntry("yunmo_next", ("yunmo_next",)),
    ArchEntry("generic", ("glm5_next",)),
    # the generic layer; owned attention (arch/inkling2)
    ArchEntry("inkling2", ("inkling2_loop",)),
    ArchEntry("dense"),  # chosen structurally (dense.supports), claims no model_type
)
FALLBACK = "generic"


def types_of(e: ArchEntry) -> tuple[str, ...]:
    """The entry's model_types (a callable entry is read live, so a renamed release takes effect)."""
    return e.model_types() if callable(e.model_types) else e.model_types


def resolve(model_type: str | None, architecture: str | None = None) -> str | None:
    """Name of the arch package for a config, or None when no entry claims it."""
    mt = (model_type or "").lower()
    for e in ENTRIES:
        if (mt, architecture or "") in e.pairs:
            return e.name
    for cand in (mt, mt.removesuffix("_text")):
        for e in ENTRIES:
            if cand and cand in types_of(e):
                return e.name
    return None


def load(name: str) -> ModuleType:
    """Import one arch package (lazily; the registry itself imports none)."""
    if name not in {e.name for e in ENTRIES}:
        raise KeyError(f"unknown architecture {name!r}")
    return importlib.import_module(f"{__package__}.{name}")


def all_blocks() -> dict[str, dict]:
    """Every arch's block declarations (imports each arch package; for reports and tests)."""
    return {e.name: load(e.name).BLOCKS for e in ENTRIES}


def declaration(attr: str, model_type: str | None) -> object | None:
    """``<arch package>.<attr>[model_type]`` of the arch serving ``model_type`` (also tried without a ``_text``
    suffix, as ``resolve`` does); None when no arch claims it or it declares nothing."""
    name = resolve(model_type)
    mt = (model_type or "").lower()
    if name is None:
        return None
    table = getattr(load(name), attr, {})
    return table.get(mt) or table.get(mt.removesuffix("_text"))


# the selection order of the round driver's layers: Flash-Next, packed Qwen3.5, dense, generic
ADAPTER_ORDER = ("qwen4", "qwen35", "dense", "generic")


def adapters() -> tuple[FamilyAdapter, ...]:
    """The four family adapters, in selection order (imported lazily, one arch package at a time)."""
    return tuple(
        importlib.import_module(f"{__package__}.{n}.adapter").ADAPTER
        for n in ADAPTER_ORDER
    )


def adapter(name: str) -> FamilyAdapter:
    """The adapter whose ``name`` is ``name`` (for example ``"qwen3_5"`` or ``"flash_next"``)."""
    for a in adapters():
        if a.name == name:
            return a
    known = ", ".join(a.name for a in adapters())
    raise KeyError(f"unknown adapter {name!r}; known: {known}")


def select_adapter(lm) -> FamilyAdapter:
    """The first adapter (in ``ADAPTER_ORDER``) whose probe claims ``lm``."""
    for a in adapters():
        if a.probe(lm):
            return a
    raise RuntimeError("no round-driver layer supports this model")


def apc_capacity(config: dict | None) -> ApcCapacity | None:
    """The APC resident-size calibration the family declares for this checkpoint's text_config, or None.

    The family is the arch that serves the text_config ``model_type``; its ``APC_CAPACITY`` entries are checked in
    order and the first whose ``match`` pairs all equal the text_config values wins. None: no calibration, and the
    APC gate admits every prompt for that shape.
    """
    text = (config or {}).get("text_config")
    if not isinstance(text, dict):
        return None
    name = resolve(text.get("model_type"))
    if name is None:
        return None
    for entry in getattr(load(name), "APC_CAPACITY", ()):
        if all(text.get(key) == value for key, value in entry.match):
            return cast(ApcCapacity, entry)
    return None


def family(config: dict | None) -> Family | None:
    """The tuned family the arch serving this checkpoint declares (``FAMILY`` in its package), or None: the console's tier and
    family name come from here, never from the checkpoint's file name."""
    cfg = config or {}
    text = cfg.get("text_config")
    for mt in (
        text.get("model_type") if isinstance(text, dict) else None,
        cfg.get("model_type"),
    ):
        name = resolve(mt if isinstance(mt, str) else None)
        declared = getattr(load(name), "FAMILY", None) if name else None
        if declared is not None:
            return cast(Family, declared)
    return None


def family_text_config(config: dict | None) -> dict:
    cfg = config or {}
    text = cfg.get("text_config")
    return text if isinstance(text, dict) else cfg


def serves_exact(model_type: object) -> str | None:
    """Arch whose ``model_types`` list holds this top-level ``model_type`` exactly (no ``_text`` fold)."""
    if not isinstance(model_type, str):
        return None
    for e in ENTRIES:
        if model_type in types_of(e):
            return e.name
    return None


def is_spec_model_type(model_type: object) -> bool:
    """True when the arch serving this top-level ``model_type`` declares a speculative drafter (MTP / DFlash)
    in its manifest: the checkpoints whose draft, verify and batch-invariant kernels are validated."""
    name = serves_exact(model_type)
    if name is None:
        return False
    m = load(name).MANIFEST
    return bool(m[Feature.SPEC_MTP].supported or m[Feature.SPEC_DFLASH].supported)


def has_native_mtp(config: dict) -> bool:
    """True when the arch serving this checkpoint config has a native MTP loader: its ``model_type`` declares a
    speculative drafter in the manifest, or the config is an unregistered Qwen4-family release."""
    from .qwen4.family import is_qwen4_family

    return is_spec_model_type(config.get("model_type")) or is_qwen4_family(config)


@functools.lru_cache(maxsize=1)
def _trait_tables() -> tuple[tuple[str, dict[str, Traits]], ...]:
    return tuple((e.name, getattr(load(e.name), "TRAITS", {})) for e in ENTRIES)


def _declared(model_type: object, model_name: str = "") -> tuple[str, Traits] | None:
    """(arch package that declares it, Traits) for a config ``model_type`` (longest declared prefix wins) or,
    failing that, a model name hint; None when no arch declares any."""
    mt = str(model_type or "").lower()
    name = model_name.lower()
    best: tuple[int, str, Traits] | None = None
    for arch, table in _trait_tables():
        for key, t in table.items():
            if mt.startswith(key) and (best is None or len(key) > best[0]):
                best = (len(key), arch, t)
    if best is not None:
        return best[1], best[2]
    for arch, table in _trait_tables():
        for t in table.values():
            if name and any(h in name for h in t.name_hints):
                return arch, t
    return None


def declares(model_type: object, model_name: str = "") -> bool:
    """True when some arch declares Traits for this ``model_type`` (longest prefix) or model name: the family has an entry
    even if no ``ArchEntry`` lists its type (Gemma-4 runs the generic layer with its own Traits)."""
    return _declared(model_type, model_name) is not None


def traits(model_type: object, model_name: str = "") -> Traits:
    """Declared ``Traits`` of a config ``model_type`` or model name; the all-default ``Traits()`` when none.

    Pass the CHECKPOINT's ``model_type`` (its ``config.json``, the engine's ``_config``), never the loaded model's: a
    family loader may hand mlx-vlm another name (a ``qwen4_moe`` checkpoint loads as ``qwen4_exp``), and a declaration
    asked by that name is silently off."""
    found = _declared(model_type, model_name)
    return found[1] if found else Traits()


def traits_exact(model_type: object) -> Traits:
    """``Traits`` declared under exactly this ``model_type`` (no prefix match); the all-default ``Traits()`` when none.
    For a trait that holds on one backbone only, where a family variant sharing the prefix is a different head."""
    mt = str(model_type or "").lower()
    for _, table in _trait_tables():
        if mt in table:
            return table[mt]
    return Traits()


def assistant_settings() -> tuple[str, ...]:
    """Every setting name some family's Traits declares for its assistant drafter."""
    return tuple(
        sorted(
            {
                t.assistant_setting
                for _, ts in _trait_tables()
                for t in ts.values()
                if t.assistant_setting
            }
        )
    )


def chat_encoder(model_type: object) -> ModuleType | None:
    """The family's chat-encoder module, or None. ``Traits.chat_encoder`` names a module inside the arch package
    that declares the Traits (``deepseek_v4_chat`` under ``arch.generic``); the module exposes ``install``,
    ``CARD_TEMPLATE`` and ``render`` as the engine and the model card use them."""
    found = _declared(model_type)
    if found is None or not found[1].chat_encoder:
        return None
    arch, t = found
    return importlib.import_module(f"{__package__}.{arch}.{t.chat_encoder}")


def collect(func_name: str) -> list:
    """Results of every arch package's ``func_name()`` hook (arch packages without the hook add nothing)."""
    out: list = []
    for e in ENTRIES:
        f = getattr(load(e.name), func_name, None)
        if f is not None:
            out.extend(f())
    return out


def structural_family_hint(config: dict) -> str | None:
    """A diagnostic hint, never permission to change a model's serving arithmetic.

    Sizes may change; require the distinctive groups of configuration properties instead of a name.
    """
    text = family_text_config(config)
    if all(key in text for key in ("hc_count", "indexer_head_dim", "ple_layer_ids")):
        return "qwen4 (hc_count, indexer_head_dim, ple_layer_ids)"
    if all(
        key in text
        for key in (
            "linear_key_head_dim",
            "linear_value_head_dim",
            "linear_num_key_heads",
            "full_attention_interval",
        )
    ):
        return "qwen35 (linear_key_head_dim, linear_value_head_dim, linear_num_key_heads, full_attention_interval)"
    return None


def load_hooks(config: dict | None) -> LoadHooks:
    """A fresh ``LoadHooks`` for a checkpoint config: the ``LOAD_HOOKS`` of the arch serving its (or its text
    sub-config's) ``model_type``; the no-op defaults when none declares any."""
    cfg = config or {}
    text = cfg.get("text_config")
    types = [
        cfg.get("model_type"),
        text.get("model_type") if isinstance(text, dict) else None,
    ]
    for mt in types:
        name = resolve(mt if isinstance(mt, str) else None)
        factory = getattr(load(name), "LOAD_HOOKS", None) if name else None
        if factory is not None:
            return cast(LoadHooks, factory())
    # no arch serves this model_type: say so when it is a known architecture under an unregistered name
    from .qwen4.family import note_unregistered_qwen4

    name = note_unregistered_qwen4(cfg)
    if name is not None:
        from yunshu_engine.exceptions import UnregisteredArchitectureError

        raise UnregisteredArchitectureError(
            f"model_type {name!r} is a Qwen4-Exp architecture the registry does not name: add it to "
            "QWEN4_MODEL_TYPES in python/yunshu_engine/arch/qwen4/family.py (serving it on the generic "
            "path would silently skip its MTP, PLE, QSA and fused gates)"
        )
    factory = getattr(load(FALLBACK), "LOAD_HOOKS", None)
    hooks = factory() if factory is not None else LoadHooks()
    hooks.before_load(cfg)
    return cast(LoadHooks, hooks)


@functools.lru_cache(maxsize=1)
def tokenizer_fence_classes() -> tuple[type, ...]:
    """Tokenizer classes whose prefix-fence reuse is certified, from each arch package's optional
    ``tokenizer_fence_classes()``; an arch whose import fails contributes nothing."""
    out: list[type] = []
    for e in ENTRIES:
        try:
            f = getattr(load(e.name), "tokenizer_fence_classes", None)
            if f is not None:
                out.extend(f())
        except ImportError:
            continue
    return tuple(out)


def _config_of(model_path) -> dict | None:
    """The checkpoint's ``config.json`` as a dict; None when it is missing or unreadable."""
    try:
        config = json.loads((Path(model_path) / "config.json").read_text())
    except (OSError, ValueError):
        return None
    return config if isinstance(config, dict) else None


def external_bytes_read(model_path) -> int:
    """Bytes of the checkpoint the loader leaves on disk (0 when the config is missing or no arch claims it)."""
    config = _config_of(model_path)
    if config is None:
        return 0
    return load_hooks(config).external_bytes_read(model_path)


def prepare_module(model_path) -> ModuleType | None:
    """The ``PREPARE`` module of the arch serving a checkpoint (its one-time repack job), or None when the config
    is missing or no arch declares one."""
    config = _config_of(model_path)
    if config is None:
        return None
    text = config.get("text_config")
    for mt in (
        config.get("model_type"),
        text.get("model_type") if isinstance(text, dict) else None,
    ):
        name = resolve(mt if isinstance(mt, str) else None)
        if name is not None:
            return getattr(load(name), "PREPARE", None)
    return None
