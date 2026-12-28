from __future__ import annotations

"""Yunshu Gateway — Rate limiting middleware.

Token bucket rate limiter per client IP. Configurable RPM + token limits.
(There is no per-key override: this engine has one owner, so limiting is purely
per-IP.)

Memory safety: LRU eviction + TTL expiry prevents unbounded growth from
unique-IP DoS. Configurable via environment:
"""


import threading
import time
from collections import OrderedDict

from starlette.datastructures import Headers

from yunshu_engine import settings


class _TokenBucket:
    """Simple token bucket rate limiter with TTL tracking."""

    def __init__(self, rate: float, capacity: int):
        self.rate = rate  # Tokens per second
        self.capacity = capacity
        self.tokens = float(capacity)
        self.last_refill = time.monotonic()
        self.last_used = time.monotonic()
        self._lock = threading.Lock()

    def consume(self, tokens: int = 1) -> bool:
        with self._lock:
            now = time.monotonic()
            elapsed = now - self.last_refill
            self.tokens = min(self.capacity, self.tokens + elapsed * self.rate)
            self.last_refill = now

            if self.tokens >= tokens:
                self.tokens -= tokens
                self.last_used = now
                return True
            return False

    def refund(self, tokens: int = 1) -> None:
        """Undo a previous consume() — used when the downstream request
        failed authn/authz and shouldn't count against the user's bucket.

        Closes the DoS vector where a third party with a leaked
        key could exhaust a victim's rate-limit bucket by spamming 401/403s.
        """
        with self._lock:
            self.tokens = min(self.capacity, self.tokens + tokens)

    def is_expired(self, ttl: float) -> bool:
        return (time.monotonic() - self.last_used) > ttl


class _LRUBucketCache:
    """OrderedDict-backed LRU cache for IP token buckets.

    Evicts oldest/unused entries when max capacity is reached.
    Also supports TTL-based expiry for inactive buckets.
    """

    def __init__(
        self, rate: float, capacity: int, max_buckets: int = 10000, ttl: float = 600.0
    ):
        self._rate = rate
        self._capacity = capacity
        self._max_buckets = max_buckets
        self._ttl = ttl
        self._buckets: OrderedDict[str, _TokenBucket] = OrderedDict()
        self._lock = threading.Lock()

    def get_or_create(self, key: str) -> _TokenBucket:
        with self._lock:
            if key in self._buckets:
                self._buckets.move_to_end(key)
                return self._buckets[key]

            if len(self._buckets) >= self._max_buckets:
                self._evict()

            bucket = _TokenBucket(rate=self._rate, capacity=self._capacity)
            self._buckets[key] = bucket
            return bucket

    def _evict(self) -> None:
        """Evict expired buckets first, then LRU until under max."""
        expired = [k for k, b in self._buckets.items() if b.is_expired(self._ttl)]
        for k in expired:
            del self._buckets[k]

        while len(self._buckets) >= self._max_buckets:
            self._buckets.popitem(last=False)

    def cleanup_expired(self) -> int:
        """Remove all expired buckets. Returns count removed."""
        with self._lock:
            expired = [k for k, b in self._buckets.items() if b.is_expired(self._ttl)]
            for k in expired:
                del self._buckets[k]
            return len(expired)

    def __len__(self) -> int:
        return len(self._buckets)

    def __contains__(self, key: str) -> bool:
        return key in self._buckets


class RateLimitMiddleware:
    """Per-IP rate limiting.

    Memory-safe: LRU eviction prevents unbounded bucket growth from unique-IP
    DoS. Buckets also expire after a configurable TTL of inactivity.

    IP source security:
    - By default, uses the direct client IP (ignores X-Forwarded-For).
    - Set YUNSHU_TRUSTED_PROXIES to a comma-separated list of trusted proxy IPs.
      Only when the direct client is a trusted proxy will X-Forwarded-For be used.
    - Without trusted proxies configured, X-Forwarded-For is ignored to prevent
      spoofing attacks where clients inject arbitrary IPs to bypass rate limits.

    Configured via environment:
      YUNSHU_RATE_LIMIT_RPM — requests per minute (default: 120)
      YUNSHU_TRUSTED_PROXIES — comma-separated trusted proxy IPs (default: none)
    """

    PUBLIC_PATHS = {
        "/health",
        "/health/ready",
        "/health/live",
        "/docs",
        "/openapi.json",
        "/redoc",
        "/metrics",
    }
    # Prefixes that are exempt from rate limiting (monitoring, admin health)
    PUBLIC_PREFIXES = (
        "/api/v1/admin/hardware",
        "/api/v1/admin/memory",
        "/api/v1/admin/metrics",
    )

    def __init__(self, app, rpm: int | None = None):
        self.app = app
        rpm = rpm or settings.get("YUNSHU_RATE_LIMIT_RPM") or 120
        self._rpm = rpm
        self._bucket_cache = _LRUBucketCache(
            rate=rpm / 60.0,
            capacity=rpm,
            max_buckets=10000,
            ttl=600.0,
        )
        # Trusted proxies for X-Forwarded-For validation
        self._trusted_proxies: set[str] = set(settings.get("YUNSHU_TRUSTED_PROXIES"))

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return
        is_websocket = scope["type"] == "websocket"
        path = scope["path"]
        headers = Headers(scope=scope)
        if (
            path in self.PUBLIC_PATHS
            or any(path.startswith(p) for p in self.PUBLIC_PREFIXES)
            # CORS preflight (OPTIONS) must pass through without rate limiting:
            # browsers send OPTIONS without Authorization headers, and the inner
            # CORSMiddleware needs to respond first.
            or scope.get("method") == "OPTIONS"
        ):
            await self.app(scope, receive, send)
            return

        # Per-IP rate limiting (LRU + TTL safe).
        # Security: only trust X-Forwarded-For when the direct client is a
        # configured trusted proxy. This prevents header spoofing attacks.
        client = scope.get("client")
        direct_ip = client[0] if client else "unknown"
        client_ip = direct_ip
        if self._trusted_proxies and direct_ip in self._trusted_proxies:
            forwarded = headers.get("x-forwarded-for")
            if forwarded:
                # Take the LAST entry (appended by the trusted proxy), not
                # the first (which could be spoofed by the client).
                client_ip = forwarded.split(",")[-1].strip()
        bucket = self._bucket_cache.get_or_create(client_ip)

        if not bucket.consume():
            retry_after = int(60 / max(self._rpm, 1)) + 1
            if (
                is_websocket
            ):  # closed before it is accepted: the client sees a refused handshake
                await receive()
                await send(
                    {
                        "type": "websocket.close",
                        "code": 1013,
                        "reason": "Rate limit exceeded",
                    }
                )
                return
            # Path-aware envelope (OpenAI / Anthropic / JSON-RPC for /v1/mcp).
            from ..error_envelope import format_error_response

            response = format_error_response(
                path,
                "Rate limit exceeded",
                429,
                retry_after=retry_after,
            )
            await response(scope, receive, send)
            return

        async def send_wrapper(message):
            # Refund the IP-level bucket on auth failure so failed-auth attempts
            # don't let an unauthenticated client exhaust a victim IP's quota.
            if message["type"] == "http.response.start" and message["status"] in (
                401,
                403,
            ):
                bucket.refund()
            await send(message)

        await self.app(scope, receive, send_wrapper)
