"""Local API-key store: named keys with scopes, expiry and per-key quotas.

One file, ``~/.yunshu/keys.json`` (0600), holds the key *configuration*: only a SHA-256 of
the secret plus a short display prefix are stored; the secret is shown once, at creation or
rotation. The counters (per-day usage, the rolling quota window) live in ``quota.QuotaLedger``.

``YUNSHU_AUTH_TOKEN`` stays the admin key and is checked by the callers before this store.
With no keys in the store nothing here changes behaviour.

Request path cost: one dict lookup by hash (lock-free: the table is replaced, never mutated),
then a short lock around integer counters.
"""

from __future__ import annotations

import atexit
import contextlib
import fcntl
import logging
import os
import secrets
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from yunshu_common.keys import (
    QUOTA_FIELDS,
    RELOAD_CHECK_S,
    REQUEST_CLASSES,
    SCOPES,
    SECRET_PREFIX,
    KeyRecord,
    default_path,
    hash_secret,
    load_key_file,
    marker_path,
    unusable_reason,
)
from yunshu_gateway.stores._jsonstore import atomic_write_json

from .principal import ADMIN_TOKEN, AuthFailureError, Principal
from .quota import QuotaLedger

logger = logging.getLogger(__name__)

# shown to API callers, so no local paths
locked_message = (
    "The API key file cannot be read, so API keys are refused. On the Mac that runs Yunshu, "
    "open the console's Keys page or the engine log to repair it."
)


class KeyFileBusyError(OSError):
    """Another process has held the key file's lock for too long."""


class KeyStore:
    lock_wait_s = 2.0

    def __init__(self, path: Path | None = None) -> None:
        self.path = Path(path) if path else default_path()
        self._lock = threading.Lock()
        self._keys: dict[str, KeyRecord] = {}
        self._by_hash: dict[str, KeyRecord] = {}
        self._mtime: float | None = None
        self._next_check = 0.0
        self.problem: str | None = None
        self.ledger = QuotaLedger(
            self.path.with_name("keys-usage.json"), lambda: self._keys
        )
        self._load()

    def _stat(self) -> float | None:
        try:
            return self.path.stat().st_mtime
        except OSError:
            return None

    def _load(self) -> None:
        self._mtime = self._stat()
        keys, problem = load_key_file(self.path)
        if problem and problem != self.problem:
            logger.error(
                "API key file %s is %s but API keys were set up: auth stays on and unknown keys are "
                "refused. Restore the file, or create a new key on the console's Keys page on this Mac; "
                "to run without keys delete both %s and %s.",
                self.path,
                problem,
                self.path,
                marker_path(self.path),
            )
        self.problem = problem
        if problem is None:  # else keep what we had
            self._install(keys)
            if keys:
                self._set_marker(True)

    def _set_marker(self, on: bool) -> None:
        marker = marker_path(self.path)
        try:
            if not on:
                marker.unlink(missing_ok=True)
            elif not marker.exists():
                os.close(os.open(marker, os.O_WRONLY | os.O_CREAT, 0o600))
        except OSError as exc:
            logger.warning("could not update %s: %s", marker, exc)

    def _install(self, keys: dict[str, KeyRecord]) -> None:
        self._keys = keys
        self._by_hash = {
            k.hash: k for k in keys.values()
        }  # replaced whole: lock-free reads
        self.ledger.ensure(keys)

    @staticmethod
    def _lock_file(fd: int) -> None:
        """Take the cross-process lock, or raise ``KeyFileBusyError`` after ``lock_wait_s``: a hung holder must not
        hang the caller."""
        deadline = time.monotonic() + KeyStore.lock_wait_s
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return
            except BlockingIOError:
                if time.monotonic() >= deadline:
                    raise KeyFileBusyError(
                        "another process is changing the keys; nothing was changed, try again"
                    ) from None
                time.sleep(0.02)

    @contextlib.contextmanager
    def _changing(self) -> Iterator[None]:
        """One change at a time, across processes (the server and ``yunshu keys``), made on what the file holds
        now rather than on a table read a while ago."""
        self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        lock = self.path.with_name(self.path.name + ".lock")
        fd = os.open(lock, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            # waited for outside ``_lock``: a request that re-reads the file must not queue behind this
            self._lock_file(fd)
            with self._lock:
                self._load()
                yield
        finally:
            os.close(fd)

    def _commit(self, keys: dict[str, KeyRecord]) -> None:
        """Save ``keys``, then make them live: a failed write raises and leaves the table as it was."""
        if self.problem:  # keep the file we could not read
            aside = f"{self.path.name}.unreadable-{int(time.time())}"
            with contextlib.suppress(OSError):
                os.link(self.path, self.path.with_name(aside))
        atomic_write_json(
            self.path,
            {"version": 1, "keys": [k.to_dict() for k in keys.values()]},
            private=True,
            ensure_ascii=True,
            indent=1,
        )
        self._set_marker(bool(keys))
        self.problem = None
        self._install(keys)
        self._mtime = self._stat()

    def flush(self, force: bool = False) -> None:
        self.ledger.flush(force)

    def _refresh(self) -> None:
        """Pick up edits made by another process (at most one stat per second)."""
        now = time.monotonic()
        if now < self._next_check:
            return
        self._next_check = now + RELOAD_CHECK_S
        # a problem can be repaired without a new mtime (permissions), so keep looking
        if self.problem or self._stat() != self._mtime:
            with self._lock:
                self._load()

    # ── queries ────────────────────────────────────────────────────────
    def has_keys(self) -> bool:
        """True when keys switch auth on, including keys that cannot be read right now."""
        self._refresh()
        return bool(self._keys) or self.problem is not None

    def has_admin_key(self) -> bool:
        """An admin-scope key that works now."""
        self._refresh()
        now = time.time()
        return any(
            "admin" in k.scopes and unusable_reason(k, now) is None
            for k in self._keys.values()
        )

    def locked(self) -> bool:
        """Keys were set up but none is known: every key is refused until the file is repaired."""
        self._refresh()
        return self.problem is not None and not self._keys

    def lookup(self, secret: str) -> KeyRecord | None:
        self._refresh()
        rec = self._by_hash.get(hash_secret(secret))
        if rec is None and self._stat() != self._mtime:
            # another process (the command, the console) made it within the second since the last look
            with self._lock:
                self._load()
            rec = self._by_hash.get(hash_secret(secret))
        return rec

    # ── request path ───────────────────────────────────────────────────
    def authenticate(self, secret: str, now: float | None = None) -> Principal:
        """Resolve a presented secret to a principal or raise ``AuthFailureError`` (no counting)."""
        rec = self.lookup(secret)
        if rec is None:
            raise AuthFailureError(401, "Invalid or missing API key")
        return self._principal(rec, now)

    def principal_by_id(self, key_id: str, now: float | None = None) -> Principal:
        """The principal of a stored key by id (a queued job's submitter), checked like
        ``authenticate``: a key deleted, disabled or expired since submission fails."""
        self._refresh()
        rec = self._keys.get(key_id)
        if rec is None:
            raise AuthFailureError(
                401, "The API key that submitted this job no longer exists"
            )
        return self._principal(rec, now)

    @staticmethod
    def _principal(rec: KeyRecord, now: float | None) -> Principal:
        why = unusable_reason(rec, now)
        if why:
            raise AuthFailureError(401, why)
        return Principal(
            "key",
            frozenset(rec.scopes),
            rec.id,
            rec.name,
            background=rec.request_class == "background",
        )

    def admit(self, principal: Principal, now: float | None = None) -> None:
        """Count a request against the key's quotas; raise ``QuotaExceededError`` (nothing counted).
        On success the key's concurrency slot is held until ``release``."""
        rec = self._keys.get(principal.key_id or "")
        if rec is None:
            raise AuthFailureError(401, "Invalid or missing API key")
        self.ledger.admit(rec.id, rec.quotas, time.time() if now is None else now)

    def check(self, key_id: str, now: float | None = None) -> None:
        """The key still works and has tokens left, without counting a request: ``AuthFailureError`` or
        ``QuotaExceededError``."""
        now = time.time() if now is None else now
        self.principal_by_id(key_id, now)
        self.ledger.check_tokens(key_id, self._keys[key_id].quotas, now)

    def release(self, key_id: str | None) -> None:
        self.ledger.release(key_id)

    def reserve(self, key_id: str | None, tokens: int, now: float | None = None) -> int:
        """Hold ``tokens`` of the key's daily token quota for a running request (``QuotaExceededError`` when none is
        left); 0 for a request without a key or a key without a token quota."""
        rec = self._keys.get(key_id or "")
        if rec is None:
            return 0
        return self.ledger.reserve(
            rec.id, rec.quotas, tokens, time.time() if now is None else now
        )

    def unreserve(self, key_id: str | None, tokens: int) -> None:
        self.ledger.unreserve(key_id, tokens)

    def account(self, *args: Any, **kwargs: Any) -> None:
        """Add a finished request's tokens (once, from ``x_yunshu.record_done``) or an error."""
        self.ledger.account(*args, **kwargs)

    # ── admin ──────────────────────────────────────────────────────────
    @staticmethod
    def _new_secret() -> str:
        return SECRET_PREFIX + secrets.token_urlsafe(32)

    @staticmethod
    def _class(value: Any) -> str:
        if value not in REQUEST_CLASSES:
            raise ValueError(f"class must be one of {', '.join(REQUEST_CLASSES)}")
        return str(value)

    @staticmethod
    def _clean(
        scopes: Any, quotas: Any, expires: Any
    ) -> tuple[tuple[str, ...] | None, dict[str, int | None] | None, Any]:
        if scopes is not None:
            if not isinstance(scopes, (list, tuple)) or not scopes:
                raise ValueError("scopes must be a non-empty list")
            bad = [s for s in scopes if s not in SCOPES]
            if bad:
                raise ValueError(f"unknown scope {bad[0]!r}; use {', '.join(SCOPES)}")
            scopes = tuple(dict.fromkeys(scopes))
        if quotas is not None:
            if not isinstance(quotas, dict):
                raise ValueError("quotas must be an object")
            out: dict[str, int | None] = {}
            for k, v in quotas.items():
                if k not in QUOTA_FIELDS:
                    raise ValueError(
                        f"unknown quota {k!r}; use {', '.join(QUOTA_FIELDS)}"
                    )
                if v is not None and (
                    isinstance(v, bool) or not isinstance(v, int) or v < 0
                ):
                    raise ValueError(
                        f"quota {k} must be a non-negative integer or null"
                    )
                out[k] = v or None  # 0 / null = unlimited
            quotas = out
        if expires is not None and (
            isinstance(expires, bool) or not isinstance(expires, (int, float))
        ):
            raise ValueError("expires must be an epoch-seconds number or null")
        return scopes, quotas, expires

    def create(
        self,
        name: str,
        scopes: list[str] | None = None,
        quotas: dict | None = None,
        expires: float | None = None,
        request_class: str = "interactive",
    ) -> tuple[KeyRecord, str]:
        if not name or not name.strip():
            raise ValueError("name is required")
        sc, qu, ex = self._clean(scopes or ["infer"], quotas or {}, expires)
        secret = self._new_secret()
        rec = KeyRecord(
            id="key_" + uuid.uuid4().hex[:12],
            name=name.strip()[:80],
            prefix=secret[: len(SECRET_PREFIX) + 4],
            hash=hash_secret(secret),
            created=time.time(),
            scopes=sc or ("infer",),
            expires=ex,
            quotas={k: (qu or {}).get(k) for k in QUOTA_FIELDS},
            request_class=self._class(request_class),
        )
        with self._changing():
            keys = dict(self._keys)
            keys[rec.id] = rec
            self._commit(keys)
        return rec, secret

    def update(self, key_id: str, patch: dict) -> KeyRecord:
        with self._changing():
            rec = self._keys.get(key_id)
            if rec is None:
                raise KeyError(key_id)
            sc, qu, ex = self._clean(
                patch.get("scopes"), patch.get("quotas"), patch.get("expires")
            )
            new = KeyRecord.from_dict(rec.to_dict())
            if "name" in patch:
                if not str(patch["name"] or "").strip():
                    raise ValueError("name must not be empty")
                new.name = str(patch["name"]).strip()[:80]
            if "enabled" in patch:
                if not isinstance(patch["enabled"], bool):
                    raise ValueError("enabled must be a boolean")
                new.enabled = patch["enabled"]
            if sc is not None:
                new.scopes = sc
            if qu is not None:
                new.quotas = {**rec.quotas, **qu}
            if "expires" in patch:
                new.expires = ex
            if "class" in patch:
                new.request_class = self._class(patch["class"])
            keys = dict(self._keys)
            keys[key_id] = new
            self._commit(keys)
            return new

    def rotate(self, key_id: str) -> tuple[KeyRecord, str]:
        with self._changing():
            rec = self._keys.get(key_id)
            if rec is None:
                raise KeyError(key_id)
            secret = self._new_secret()
            new = KeyRecord.from_dict(rec.to_dict())
            new.hash = hash_secret(secret)
            new.prefix = secret[: len(SECRET_PREFIX) + 4]
            keys = dict(self._keys)
            keys[key_id] = new
            self._commit(keys)
            return new, secret

    def delete(self, key_id: str) -> None:
        with self._changing():
            if key_id not in self._keys:
                raise KeyError(key_id)
            keys = {k: v for k, v in self._keys.items() if k != key_id}
            self._commit(keys)
            self.ledger.forget(key_id)

    def public(self, rec: KeyRecord) -> dict[str, Any]:
        d = rec.to_dict()
        d.pop("hash", None)
        now = time.time()
        d.update(self.ledger.window(rec.id, now))
        d["expired"] = rec.expires is not None and now >= rec.expires
        return d

    def list_keys(self) -> list[dict[str, Any]]:
        self._refresh()
        return [self.public(k) for k in self._keys.values()]

    def usage(
        self, key_id: str | None = None, since: str | None = None
    ) -> list[dict[str, Any]]:
        """Per-day rows ``{key, name, day, requests, prompt_tokens, completion_tokens, cached_tokens, errors}``."""
        names = {kid: rec.name for kid, rec in self._keys.items()}
        return self.ledger.usage(names, key_id, since)


_store: KeyStore | None = None
_store_lock = threading.Lock()


def get_store() -> KeyStore:
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                _store = KeyStore()
                atexit.register(_store.flush)
    return _store


def configure(path: Path | str | None) -> KeyStore:
    """Point the process-wide store at ``path`` (tests, embedding); ``None`` re-reads the default."""
    global _store
    with _store_lock:
        if _store is not None:
            _store.flush()
        _store = KeyStore(Path(path) if path else None)
        return _store


def principal_for(presented: str | None, static_token: str | None) -> Principal | None:
    """Principal for a presented secret: the admin token first, then the key store.
    Returns None when nothing matches (the caller answers 401)."""
    if not presented:
        return None
    if static_token:
        from yunshu_common.token_compare import tokens_equal

        if tokens_equal(presented, static_token):
            return ADMIN_TOKEN
    store = get_store()
    if not store.has_keys():
        return None
    try:
        return store.authenticate(presented)
    except AuthFailureError:
        return None
