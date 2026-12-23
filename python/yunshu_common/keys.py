"""The API-key file as every process reads it: the record, its validity rule and a read-only reader.

``~/.yunshu/keys.json`` holds only a SHA-256 of each secret. The gateway's ``KeyStore`` (security/key_store.py) writes
the file and keeps quotas; the console process, which only has to decide whether a presented key is valid, reads it
here without importing the gateway.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SCOPES = ("infer", "admin")
QUOTA_FIELDS = ("requests_per_day", "tokens_per_day", "max_concurrent")
SECRET_PREFIX = "ysk-"
RELOAD_CHECK_S = 1.0
REQUEST_CLASSES = ("interactive", "background")


def hash_secret(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8", "surrogatepass")).hexdigest()


def default_path() -> Path:
    from yunshu_engine import paths

    return paths.home() / "keys.json"


def console_token_path(keys_path: Path | None = None) -> Path:
    """Where ``yunshu service install`` leaves the console's own engine credential (0600, beside the key file)."""
    return (Path(keys_path) if keys_path else default_path()).with_name(
        "console-engine-token"
    )


def read_console_token(keys_path: Path | None = None) -> str | None:
    """The secret in the console credential file, or None when there is none."""
    try:
        text = console_token_path(keys_path).read_text().strip()
    except OSError:
        return None
    return text or None


@dataclass
class KeyRecord:
    id: str
    name: str
    prefix: str
    hash: str
    created: float
    enabled: bool = True
    scopes: tuple[str, ...] = ("infer",)
    expires: float | None = None
    quotas: dict[str, int | None] = field(default_factory=dict)
    request_class: str = "interactive"  # ``class`` in the file and the API

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "prefix": self.prefix,
            "hash": self.hash,
            "created": self.created,
            "enabled": self.enabled,
            "scopes": list(self.scopes),
            "expires": self.expires,
            "quotas": {k: self.quotas.get(k) for k in QUOTA_FIELDS},
            "class": self.request_class,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> KeyRecord:
        return cls(
            id=d["id"],
            name=d.get("name", ""),
            prefix=d.get("prefix", ""),
            hash=d["hash"],
            created=float(d.get("created", 0)),
            enabled=bool(d.get("enabled", True)),
            scopes=tuple(s for s in d.get("scopes", ["infer"]) if s in SCOPES),
            expires=d.get("expires"),
            quotas={k: (d.get("quotas") or {}).get(k) for k in QUOTA_FIELDS},
            request_class="background"
            if d.get("class") == "background"
            else "interactive",
        )


def marker_path(path: Path) -> Path:
    """Exists while the key file holds keys: tells "keys were set up and the file is gone" from "never set up"."""
    return path.with_name(path.stem + ".configured")


def _present(path: Path) -> bool:
    try:
        path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True
    return True


def load_key_file(path: Path) -> tuple[dict[str, KeyRecord], str | None]:
    """``(records by id, problem)``. ``problem`` is None for a good file or for keys that were never set up,
    else ``"unreadable"`` / ``"missing"``: the records are then unknown and nobody may take that as "no keys"."""
    try:
        data = json.loads(path.read_text())
        records = (KeyRecord.from_dict(d) for d in data["keys"])
        return {rec.id: rec for rec in records}, None
    except (FileNotFoundError, NotADirectoryError):
        return {}, "missing" if _present(marker_path(path)) else None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}, "unreadable"


def read_key_file(path: Path) -> dict[str, KeyRecord] | None:
    """The records of the key file by id; ``{}`` when keys were never set up; None when they cannot be known
    right now (see ``load_key_file``): the caller keeps what it had."""
    keys, problem = load_key_file(path)
    return None if problem else keys


def _mtime(path: Path) -> float | None:
    try:
        return path.stat().st_mtime
    except OSError:
        return None


def unusable_reason(rec: KeyRecord, now: float | None = None) -> str | None:
    """Why a stored key cannot authenticate (disabled / expired), or None."""
    now = time.time() if now is None else now
    if not rec.enabled:
        return "This API key is disabled"
    if rec.expires is not None and now >= rec.expires:
        return "This API key has expired"
    return None


class KeyFileReader:
    """Read-only view of the key file, re-read when another process changes it (at most one stat per second)."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else default_path()
        self._mtime: float | None = None
        self._next_check = 0.0
        self._by_hash: dict[str, KeyRecord] = {}
        self.problem: str | None = None
        self._reload()

    def _reload(self) -> None:
        self._mtime = _mtime(self.path)
        keys, self.problem = load_key_file(self.path)
        if self.problem is None:
            self._by_hash = {k.hash: k for k in keys.values()}

    def _refresh(self) -> None:
        now = time.monotonic()
        if now < self._next_check:
            return
        self._next_check = now + RELOAD_CHECK_S
        # a problem can be repaired without a new mtime (permissions), so keep looking
        if self.problem or _mtime(self.path) != self._mtime:
            self._reload()

    def has_keys(self) -> bool:
        """True when keys switch auth on, including keys that cannot be read right now."""
        self._refresh()
        return bool(self._by_hash) or self.problem is not None

    @property
    def locked(self) -> bool:
        """Keys were set up but none is known: every key is refused until the file is repaired."""
        self._refresh()
        return self.problem is not None and not self._by_hash

    def has_scope(self, secret: str, scope: str, now: float | None = None) -> bool:
        """True when ``secret`` is a usable stored key that carries ``scope``."""
        self._refresh()
        rec = self._by_hash.get(hash_secret(secret))
        return (
            rec is not None
            and unusable_reason(rec, now) is None
            and scope in rec.scopes
        )

    def is_valid(self, secret: str, now: float | None = None) -> bool:
        """True when ``secret`` is a stored key that is enabled and not expired."""
        self._refresh()
        rec = self._by_hash.get(hash_secret(secret))
        return rec is not None and unusable_reason(rec, now) is None
