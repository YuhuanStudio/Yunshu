"""Where this server keeps its maintenance pause, so a restart during one comes back paused.

One file per listen address: a second server on the same Mac (another port) must not inherit the pause.
Unset (tests, an app started without ``yunshu serve``) means nothing is read or written.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from yunshu_engine import paths

_path: Path | None = None


def use(address: object) -> None:
    global _path
    name = re.sub(r"[^A-Za-z0-9]+", "-", str(address)).strip("-")
    _path = paths.home() / f"maintenance-{name}.json"


def apply(manager: Any) -> None:
    if _path is not None:
        manager.keep_pause_in(_path)
