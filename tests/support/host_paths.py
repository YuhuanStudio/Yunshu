"""Skip probe for tests that read real checkpoints or corpora on the benchmark volume (/Volumes/P5Plus, /Volumes/Micron).

A volume can be unmounted (ENOENT), or mounted but refuse a read with EINVAL (the M3 helper, 2026-11-20). Both are
OSError, and Path.exists() re-raises the EINVAL case, so callers ask this instead of calling exists()/is_file()/open().
"""

from __future__ import annotations

import os
from pathlib import Path


def unreadable_reason(path) -> str | None:
    """None when ``path`` (a file or a directory) can be read here; otherwise a skip reason naming it and the errno."""
    path = Path(path)
    try:
        if path.is_dir():
            with os.scandir(path) as entries:
                next(entries, None)
        else:
            with open(path, "rb") as f:
                f.read(1)
    except OSError as e:
        return f"{path} is not readable on this machine ({e.strerror or e})"
    return None
