"""Short-lived inference credentials held in memory only (``POST /v1/yunshu/session-secrets``).

For a program an administrator starts on their behalf (the console's coding agent): it needs to call the models and
must not hold the administrator's credential. Such a secret is not an API key: it is never written to the key file, does
not switch authentication on, is not listed or counted as a key, and grants inference alone. Only its hash is kept. It
lapses unless whoever registered it registers it again, so a caller that died leaves nothing, and an engine restart
forgets it until that next registration.
"""

from __future__ import annotations

import threading
import time

from yunshu_common.keys import hash_secret

from .principal import Principal

_PREFIX = "ys-session-"
_MIN_CHARS = 40
_TTL_S = 600
_MAX_LIVE = 256

_lock = threading.Lock()
_live: dict[str, float] = {}  # hash -> expires


def register(secret: str, now: float | None = None) -> float:
    """Keep ``secret`` for ``_TTL_S`` from now; ValueError when it is not one or too many are held."""
    now = time.time() if now is None else now
    if not secret.startswith(_PREFIX) or len(secret) < _MIN_CHARS:
        raise ValueError(f"a session secret starts with {_PREFIX!r} and is long")
    key = hash_secret(secret)
    with _lock:
        for old in [k for k, until in _live.items() if until <= now]:
            del _live[old]
        if key not in _live and len(_live) >= _MAX_LIVE:
            raise ValueError("too many session secrets are held")
        _live[key] = now + _TTL_S
        return _live[key]


def forget(secret: str) -> None:
    with _lock:
        _live.pop(hash_secret(secret), None)


def lookup(secret: str, now: float | None = None) -> Principal | None:
    if not secret.startswith(_PREFIX):
        return None
    now = time.time() if now is None else now
    until = _live.get(hash_secret(secret))
    if until is None or until <= now:
        return None
    return Principal("session", frozenset({"infer"}), None, "agent-session")
