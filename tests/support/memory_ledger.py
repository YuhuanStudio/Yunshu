"""Test helpers for the process memory ledger (tests build ModelManagers whose entries are 'loaded' by assignment)."""

from __future__ import annotations

from typing import Any

from yunshu_engine.memory_ledger import Kind


def charge(manager: Any, model_id: str, nbytes: int | None = None) -> None:
    """Give a loaded-by-assignment entry the weights lease a real load takes (``nbytes`` defaults to its estimate)."""
    entry = manager._entries[model_id]
    entry.lease = manager._ledger.reserve(
        f"model:{model_id}",
        Kind.WEIGHTS,
        entry.estimated_bytes if nbytes is None else nbytes,
    )
