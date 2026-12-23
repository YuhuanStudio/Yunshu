"""What every JSON-file store shares: the error type, metadata validation, id minting and the atomic write.

One record is one JSON file under the store's root; a write goes to a temp file in the same directory, is
flushed and fsynced, then replaces the target, so a crash leaves the old record or the new one, never half.
"""

from __future__ import annotations

import json
import os
import secrets
from pathlib import Path
from typing import Any

MAX_METADATA_KEYS = 16


class StoreError(Exception):
    """Store-level error carrying an HTTP status and an OpenAI-style error code / param."""

    def __init__(
        self,
        status: int,
        message: str,
        code: str | None = None,
        param: str | None = None,
    ):
        super().__init__(message)
        self.status = status
        self.message = message
        self.code = code
        self.param = param


def new_id(prefix: str, nbytes: int = 12) -> str:
    return f"{prefix}_{secrets.token_hex(nbytes)}"


def check_metadata(
    metadata: Any, error: type[StoreError] = StoreError
) -> dict[str, str]:
    """OpenAI metadata: at most 16 string pairs, keys up to 64 and values up to 512 characters."""
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        raise error(
            400, "metadata must be an object of strings", "invalid_type", "metadata"
        )
    if len(metadata) > MAX_METADATA_KEYS:
        raise error(
            400,
            f"metadata can have at most {MAX_METADATA_KEYS} keys",
            "metadata_too_large",
            "metadata",
        )
    for k, v in metadata.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise error(
                400,
                "metadata keys and values must be strings",
                "invalid_type",
                "metadata",
            )
        if len(k) > 64 or len(v) > 512:
            raise error(
                400,
                "metadata keys are at most 64 and values at most 512 characters",
                "metadata_too_large",
                "metadata",
            )
    return dict(metadata)


def cut_torn_line(path: Path) -> None:
    """Before appending to a line file: drop an unfinished last line (a crash mid-append), or the
    new line would be glued to it."""
    try:
        with open(path, "r+b") as fh:
            end = fh.seek(0, os.SEEK_END)
            if not end:
                return
            fh.seek(end - 1)
            if fh.read(1) != b"\n":
                fh.seek(0)
                data = fh.read()
                start = data.rfind(b"\n") + 1
                try:  # whole but for its newline: readers already count it
                    json.loads(data[start:])
                    fh.write(b"\n")
                except ValueError:
                    fh.truncate(start)
    except FileNotFoundError:
        return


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
