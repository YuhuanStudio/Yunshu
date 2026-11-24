"""The one ownership rule of the per-handle stores (files, batches, containers): an unowned (legacy) object is open,
an admin sees everything, anyone else only their own."""

from __future__ import annotations

import re


def may_access(owner: str | None, actor: str, admin: bool) -> bool:
    return not owner or admin or owner == actor


def valid_handle(pattern: re.Pattern[str], value: object) -> bool:
    """Is ``value`` a well-formed id of this store? (A path segment is only ever built from one that is.)"""
    return isinstance(value, str) and bool(pattern.match(value))
