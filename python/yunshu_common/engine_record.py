"""Which engine the state directory belongs to: ``yunshu serve`` writes its port there.

The console only gives its admin key to that engine, so a second or a test instance, or another program that answers
like Yunshu on another port, gets none.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from yunshu_engine import paths


def record_path() -> Path:
    return paths.home() / "engine.json"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _read() -> dict | None:
    try:
        row = json.loads(record_path().read_text())
        return row if isinstance(row["port"], int) and _alive(int(row["pid"])) else None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def write(port: int) -> None:
    """Record this process as the engine of the state directory, unless another one that is alive already is."""
    row = _read()
    if row is not None and row["pid"] != os.getpid():
        return
    path = record_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"port": port, "pid": os.getpid()}))
    except OSError:
        pass  # the console then reads with what it was configured with


def port() -> int | None:
    """The running engine's port, or None."""
    row = _read()
    return row["port"] if row else None
