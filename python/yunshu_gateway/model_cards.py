"""Cards for the models this server serves (multi-model registry or the single engine)."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING

from yunshu_engine import model_offer
from yunshu_engine.model_card import ModelCard, build_model_card, with_state

if TYPE_CHECKING:
    from .registry import EngineRegistry

logger = logging.getLogger(__name__)


def _with_hub(card: ModelCard, path: str) -> ModelCard:
    """The card with what an earlier Hub lookup found (nothing is asked here): the maker of the original model, and its
    introduction, licence and languages where the checkpoint's own files have none."""
    from yunshu_engine.model_identity import converts, developer_name

    from . import model_hub

    record = (model_hub.cached(Path(path)) if model_hub.enabled() else None) or {}
    up = record.get("upstream")
    if not up:
        return card
    # the way up can end at the build itself (a conversion that names nobody): its owner made the copy, not the model
    ends_at_copy = bool(record.get("build")) and up["repo"] == (
        record.get("repository") or {}
    ).get("repo")
    if not ends_at_copy and not converts(up["author"]):
        card.developer = developer_name(up["author"])
        card.developer_hf_owner = up["author"]
    borrowed: dict = {}
    if not card.description and up.get("description"):
        card.description = up["description"]
        if up["repo"] != (record.get("repository") or {}).get("repo"):
            borrowed = {"description_from": up["repo"]}
    # a copy cannot change the terms: what its converter wrote is often the licence the original had before
    named = up.get("license") not in (None, "other")
    theirs = named and bool(record.get("build")) and not ends_at_copy
    if theirs and up["license"] != card.origin.get("license"):
        borrowed.update(license=up["license"], license_name=None, license_link=None)
    card.origin = {
        **card.origin,
        "license": card.origin.get("license") or up.get("license"),
        "languages": card.origin.get("languages") or up.get("languages") or [],
        **borrowed,
    }
    return card


def _safe_card(path: str, **kw) -> ModelCard:
    """A card even when the checkpoint directory is unreadable (never breaks /v1/models)."""
    try:
        return _with_hub(build_model_card(path, **kw), path)
    except Exception:
        logger.debug("model card derivation failed for %s", path, exc_info=True)
        mid = kw.get("model_id") or Path(path).name
        from yunshu_engine.model_identity import identity

        card = ModelCard(
            id=mid, display_name=identity(mid)["display_name"] or mid, kind="chat"
        )
        card.created = kw.get("created") or int(time.time())
        card.state = {"loaded": kw.get("loaded", False), "status": "unknown"}
        return card


def entry_card(entry, base: ModelCard | None = None) -> ModelCard:
    """The card of a registry entry. With ``base`` (the kept disk part, ``model_offer``) nothing is read from disk."""
    state = {
        "loaded": entry.is_loaded,
        "loading": entry.is_loading,
        "pinned": entry.is_pinned,
        "load_error": entry.load_error,
        "estimated_bytes": entry.estimated_bytes,
        "created": int(entry.load_time) if entry.load_time > 0 else 0,
        "engine": entry.engine,
    }
    if base is not None:
        card = with_state(base, **state)
        try:
            return _with_hub(card, entry.model_path)
        except Exception:  # noqa: BLE001 - a damaged record never empties the list
            logger.debug("no hub facts for %s", entry.model_path, exc_info=True)
            return card
    return _safe_card(
        entry.model_path,
        model_id=entry.model_id,
        model_type_name=entry.model_type.name if entry.model_type else None,
        **state,
    )


def engine_card(
    registry: EngineRegistry, model_id: str | None = None
) -> ModelCard | None:
    """The single loaded engine's card, or None when nothing is loaded."""
    engine = registry.get_engine()
    if not (engine and engine.is_loaded):
        return None
    mid = model_id or registry.display_model_id or engine.model_name
    load_time = getattr(engine, "_load_time", None) or getattr(
        engine, "load_time", None
    )
    path = (
        getattr(engine, "_model_path", None)
        or getattr(engine, "model_path", None)
        or mid
    )
    return _safe_card(
        str(path),
        model_id=mid,
        loaded=True,
        created=int(load_time) if load_time else int(time.time()),
        engine=engine,
    )


def all_cards(registry: EngineRegistry) -> list[ModelCard]:
    manager = registry.model_manager
    if manager is not None:
        return [entry_card(e) for e in manager.list_entries()]
    card = engine_card(registry)
    return [card] if card else []


def find_card(registry: EngineRegistry, model_id: str) -> ModelCard | None:
    """Resolve ``model_id`` the way inference does; None when unknown."""
    manager = registry.model_manager
    if manager is not None:
        entry = manager.get_entry(manager.resolve_model_id(model_id) or model_id)
        if entry is None:
            return None
        return entry_card(entry, model_offer.kept_card(manager, entry.model_id))
    engine = registry.get_engine()
    if not (engine and engine.is_loaded):
        return None
    served = registry.display_model_id or getattr(engine, "model_name", None)
    resolver = getattr(engine, "resolve_model_id", None)
    known = (callable(resolver) and bool(resolver(model_id))) or model_id in (
        served,
        str(served).rsplit("/", 1)[-1],
    )
    return engine_card(registry, model_id if known else None) if known else None
