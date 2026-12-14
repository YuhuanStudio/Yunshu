"""Typed ``mx.load`` wrappers: MLX types the result as ``array | dict | tuple``; every H3 checkpoint is a safetensors file,
so it is always a ``dict`` of lazily mapped arrays (plus the ``__metadata__`` strings when asked for)."""

from __future__ import annotations

from pathlib import Path
from typing import cast

import mlx.core as mx


def load_tensors(path: str | Path) -> dict[str, mx.array]:
    """Lazy tensors of a safetensors file (no data is read until they are evaluated)."""
    return cast("dict[str, mx.array]", mx.load(str(path)))


def load_tensors_with_metadata(
    path: str | Path,
) -> tuple[dict[str, mx.array], dict[str, str]]:
    """Lazy tensors and the file's ``__metadata__`` strings."""
    weights, meta = mx.load(str(path), return_metadata=True)
    return cast("dict[str, mx.array]", weights), cast("dict[str, str]", meta)
