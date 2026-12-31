"""Harnesses a killed console left running: record them while they live, end them at the next start.

Each harness leads its own process group, so it survives a console that is killed before it can stop it. A record
names the group leader, when it started (a pid alone can be reused) and which console owns it.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import threading
from pathlib import Path
from typing import Any

from yunshu_engine import paths
from yunshu_gateway.stores._jsonstore import atomic_write_json

from . import legacy

logger = logging.getLogger(__name__)
_lock = threading.Lock()  # sessions start and stop on worker threads


def default_path() -> Path:
    return paths.home() / "agent" / "running.json"


def _started(pid: int) -> str | None:
    """When ``pid`` started, or None when there is no such process."""
    done = subprocess.run(
        ["/bin/ps", "-o", "lstart=", "-p", str(pid)],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() or None


def _read(path: Path) -> list[dict[str, Any]]:
    try:
        rows = json.loads(path.read_text())
        return [r for r in rows if isinstance(r, dict) and "pid" in r]
    except (OSError, ValueError, TypeError):
        return []


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        atomic_write_json(path, rows, private=True)
    except OSError:
        logger.warning("cannot record agent processes in %s", path, exc_info=True)


def record(pid: int, path: Path | None = None) -> None:
    path = path or default_path()
    row = {"pid": pid, "started": _started(pid), "owner": os.getpid()}
    with _lock:
        _write(path, [*(r for r in _read(path) if r["pid"] != pid), row])


def forget(pid: int, path: Path | None = None) -> None:
    path = path or default_path()
    with _lock:
        rows = _read(path)
        if any(r["pid"] == pid for r in rows):
            _write(path, [r for r in rows if r["pid"] != pid])


def _sweep_homes(root: Path) -> None:
    """Remove the session folders (``<harness>/<console pid>-<session>``) of consoles that are gone."""
    for folder in root.glob("*/*-*"):
        made = re.fullmatch(r"(\d+)-[0-9a-f]{12}", folder.name)
        if made and folder.is_dir() and not folder.is_symlink():
            owner = int(made[1])
            if owner == os.getpid() or not _started(owner):
                shutil.rmtree(folder, ignore_errors=True)


def sweep(path: Path | None = None) -> int:
    """End the recorded groups whose console is gone; returns how many were ended."""
    path = path or default_path()
    keep, ended = [], 0
    for row in _read(path):
        owner, pid = row.get("owner"), row["pid"]
        if owner != os.getpid() and isinstance(owner, int) and _started(owner):
            keep.append(row)  # another console is still running it
            continue
        if row.get("started") and _started(pid) == row["started"]:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
                ended += 1
    _sweep_homes(path.parent)
    legacy.remove_credentials(path.parent)
    if path.exists():
        _write(path, keep)
    if ended:
        logger.warning("ended %d agent process(es) left by an earlier console", ended)
    return ended
