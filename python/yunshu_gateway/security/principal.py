"""Who a request is: the admin token or one API key, the scopes, and the errors authentication and admission raise."""

from __future__ import annotations

import secrets
from dataclasses import dataclass

from yunshu_common.keys import SCOPES


@dataclass
class Principal:
    """Who a request is: the admin token, or one key."""

    kind: str  # "token" | "key"
    scopes: frozenset[str]
    key_id: str | None = None
    name: str | None = None
    background: bool = False  # the key's requests yield to interactive ones


# Loopback calls the gateway makes to itself on a caller's behalf (Ollama routes, compaction)
# carry this per-process secret, so the auth middleware does not charge the same key's quotas a
# second time (a max_concurrent=1 key would otherwise 429 its own request). Never leaves the process.
INTERNAL_HEADER = "x-yunshu-internal"
INTERNAL_SECRET = secrets.token_urlsafe(24)
# With INTERNAL_HEADER: the key a queued job (a batch line) runs as, admitted and accounted
# like the key's own request. The value is a key id, or ADMIN_TOKEN's name for the static token.
INTERNAL_KEY_HEADER = "x-yunshu-internal-key"

ADMIN_TOKEN = Principal("token", frozenset(SCOPES), None, "admin-token")


class QuotaExceededError(Exception):
    def __init__(self, which: str, message: str, retry_after: int) -> None:
        super().__init__(message)
        self.which = which
        self.retry_after = max(1, int(retry_after))


class AuthFailureError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
