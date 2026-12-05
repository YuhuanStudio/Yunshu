"""What a checkpoint directory says about the model, from files alone (no load)."""

from __future__ import annotations

import os
from pathlib import Path


def hf_repo_to_path(repo: str) -> Path:
    """The Hugging Face cache snapshot directory of ``repo``, an offline lookup; raises when it is not cached."""
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(repo, local_files_only=True))


def mlx_lm_only_refusal(config: dict) -> str | None:
    """The refusal text for a checkpoint whose model type only the text library implements (mlx-vlm has no class
    for it and there is one loading path), else None: the type is unknown to both, or mlx-vlm serves it."""
    import importlib

    from .arch.formats import engine_kind

    model_type = str(config.get("model_type") or "")
    if not model_type:
        return None
    name = engine_kind.remap(model_type)
    try:
        importlib.import_module(f"mlx_vlm.models.{name}")
        return None
    except ImportError:
        pass
    try:
        importlib.import_module(f"mlx_lm.models.{name}")
    except ImportError:
        return None
    return (
        f"model type {model_type!r} is implemented only in mlx-lm; Yunshu loads and runs every checkpoint "
        "through mlx-vlm, which has no class for it, so this architecture is not supported"
    )


def incomplete_vlm_class_refusal(config: dict, model_class: object) -> str:
    """The refusal text when mlx-vlm's package for the model type has no ``Model`` / ``ModelConfig`` (mistral4 ships only the language
    module its wrapper model type uses): a text-only checkpoint of that type cannot load, and saying so beats an AttributeError."""
    return (
        f"model type {config.get('model_type')!r}: mlx-vlm ships only a language module for it ({getattr(model_class, '__name__', model_class)} "
        "has no Model / ModelConfig), reachable through its wrapper model type; Yunshu loads every checkpoint through mlx-vlm, "
        "so a stand-alone checkpoint of this type is not supported"
    )


def local_model_dir(name: str) -> str:
    """``name`` as a directory: itself when it is one, else the Hugging Face cache path of a repo id."""
    if not name or os.path.isdir(name):
        return name
    try:
        return str(hf_repo_to_path(name))
    except Exception:
        return name


def is_embedding_checkpoint(name: str | None) -> bool:
    """A sentence-transformers style embedding model: its directory has ``1_Pooling/config.json``."""
    if not isinstance(name, str) or not name:
        return False
    return os.path.isfile(
        os.path.join(local_model_dir(name), "1_Pooling", "config.json")
    )
