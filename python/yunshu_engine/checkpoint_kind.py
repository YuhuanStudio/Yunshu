"""What a checkpoint directory says about the model, from files alone (no load)."""

from __future__ import annotations

import os


def local_model_dir(name: str) -> str:
    """``name`` as a directory: itself when it is one, else the Hugging Face cache path of a repo id."""
    if not name or os.path.isdir(name):
        return name
    try:
        from mlx_lm.utils import hf_repo_to_path

        return str(hf_repo_to_path(name))
    except Exception:
        return name


def is_embedding_checkpoint(name: str | None) -> bool:
    """A sentence-transformers style embedding model: its directory has ``1_Pooling/config.json``."""
    if not isinstance(name, str) or not name:
        return False
    return os.path.isfile(os.path.join(local_model_dir(name), "1_Pooling", "config.json"))
