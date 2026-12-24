"""Is the served console build behind the source next to it? Only a source checkout can say: the build
writes a hash of what it was made from (``frontend/scripts/source-hash.mjs``), computed again here."""

from __future__ import annotations

import hashlib
from pathlib import Path

SOURCES = ("index.html", "src", "docs")


def source_dir(static_dir: Path) -> Path | None:
    """``frontend/`` of the checkout the build sits in; None for an installed package."""
    root = static_dir.resolve().parents[2] / "frontend"
    return root if (root / "src").is_dir() else None


def source_hash(root: Path) -> str:
    names: list[str] = []
    for rel in SOURCES:
        path = root / rel
        if path.is_file():
            names.append(rel)
        elif path.is_dir():
            names += [
                p.relative_to(root).as_posix()
                for p in path.rglob("*")
                if p.is_file()
                and not any(part.startswith(".") for part in p.relative_to(root).parts)
            ]
    digest = hashlib.sha1(usedforsecurity=False)
    for name in sorted(names):
        digest.update(name.encode() + b"\0" + (root / name).read_bytes() + b"\0")
    return digest.hexdigest()
