"""Files written whole or not at all, and secrets only their owner can read."""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any


def atomic_write(path: Path, data: bytes, private: bool = False) -> None:
    """Write ``data`` to a temp file next to ``path`` (fsynced) and replace ``path`` with it.

    ``private`` creates the parent directory 0700 and the file 0600 from the first byte (secrets, key stores)."""
    tmp = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        if private:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            opened = os.fdopen(
                os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb"
            )
        else:
            opened = open(tmp, "wb")  # noqa: SIM115 (closed by the with below)
        with opened as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_json(
    path: Path, rec: Any, private: bool = False, **dump_kw: Any
) -> None:
    """``rec`` as UTF-8 JSON (``ensure_ascii`` off unless overridden) written atomically."""
    dump_kw.setdefault("ensure_ascii", False)
    atomic_write(path, json.dumps(rec, **dump_kw).encode("utf-8"), private=private)
