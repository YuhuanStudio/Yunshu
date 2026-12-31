"""Where an agent may work: the configured workspace roots, and nothing outside them."""

from __future__ import annotations

import os
from pathlib import Path

from yunshu_engine import settings


class WorkspaceError(ValueError):
    """The requested project is not inside an allowed root (or is not a directory)."""


def ensure_default() -> None:
    """Make the folder agents work in by default, so a first start needs no settings. A folder somebody named themselves
    is never made: a typing error would become a directory."""
    default = settings.REGISTRY["YUNSHU_AGENT_ROOTS"].default
    if tuple(settings.get("YUNSHU_AGENT_ROOTS")) != tuple(default):
        return
    for raw in default:
        try:
            Path(os.path.expanduser(raw)).mkdir(exist_ok=True)
        except OSError:
            continue  # the page says that no folder is allowed


def create_project(name: str) -> Path:
    """A new, empty directory directly under the first root."""
    ensure_default()
    allowed = roots()
    if not allowed:
        raise WorkspaceError("No workspace root exists.")
    name = name.strip()
    if (
        not name
        or name.startswith(".")
        or len(name.encode()) > 200
        or any(c in "/\\:" or not c.isprintable() for c in name)
    ):
        raise WorkspaceError("That is not a usable folder name.")
    path = allowed[0] / name
    try:
        path.mkdir()
    except FileExistsError:
        raise WorkspaceError(f"{name} exists already.") from None
    except OSError as e:
        raise WorkspaceError(f"{name} could not be created: {e.strerror}.") from None
    return path


def roots() -> list[Path]:
    """The allowed roots, resolved (symlinks followed), existing directories only."""
    out: list[Path] = []
    for raw in settings.get("YUNSHU_AGENT_ROOTS"):
        p = Path(os.path.expanduser(str(raw))).resolve()
        if p.is_dir() and p not in out:
            out.append(p)
    return out


def resolve_project(project: str) -> Path:
    """A real directory inside one of the roots. The path is resolved before the check, so a symlink or ``..`` that
    leaves the root is refused; a root itself is allowed."""
    allowed = roots()
    if not allowed:
        raise WorkspaceError(
            "No workspace root exists. Set YUNSHU_AGENT_ROOTS to the directories the agent may work in."
        )
    try:
        path = Path(os.path.expanduser(project)).resolve()
        found = path.is_dir()
    except (OSError, ValueError):  # a name the system refuses
        found = False
    if not found:
        raise WorkspaceError(f"{project} is not a directory.")
    if not any(path == r or r in path.parents for r in allowed):
        raise WorkspaceError(
            f"{project} is outside the workspace roots ({', '.join(str(r) for r in allowed)})."
        )
    return path


def projects(limit: int = 200) -> list[dict[str, str]]:
    """Directories one level under each root (the project picker); the roots themselves come first."""
    out: list[dict[str, str]] = []
    for r in roots():
        out.append({"path": str(r), "name": r.name or str(r), "root": str(r)})
        try:
            children = sorted(
                c for c in r.iterdir() if c.is_dir() and not c.name.startswith(".")
            )
        except OSError:
            continue
        out.extend(
            {"path": str(c), "name": c.name, "root": str(r)} for c in children[:limit]
        )
    return out
