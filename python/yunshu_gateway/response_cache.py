"""Content-hash response cache for non-streaming chat/completions (opt-in: YUNSHU_RESPONSE_CACHE=1).

``ResponseCacheMiddleware`` (``middleware/response_cache.py``) is its only consumer.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, cast

from yunshu_engine import settings

logger = logging.getLogger(__name__)


@dataclass
class _CacheEntry:
    """A cached response with TTL tracking."""

    key: str
    response: Any
    created_at: float = field(default_factory=time.monotonic)
    last_accessed: float = field(default_factory=time.monotonic)
    access_count: int = 0
    size_bytes: int = 0


def _register_probe(cache: ResponseCache) -> None:
    import weakref

    from .memory_ledger import register_host_structure

    ref = weakref.ref(cache)

    def probe():
        c = ref()
        if c is None:
            return None
        return {
            "entries": len(c._entries),
            "max_entries": c._max_entries,
            "bytes": c._total_memory,
            "max_bytes": c._max_memory,
        }

    register_host_structure("response_cache", probe)


class ResponseCache:
    """Content-hash based response cache for non-streaming requests.

    Caches identical requests (same model + messages + params) using a
    content-hash of the request as cache key.  TTL-based expiration
    prevents stale entries.

    Only enabled when YUNSHU_RESPONSE_CACHE=1 is set.

    Thread-safe: uses asyncio.Lock for async compatibility.
    LRU eviction uses OrderedDict for O(1) operations.

    IMPORTANT: Should NOT be used for:
      - Streaming requests (each chunk is different)
      - n>1 completions (each choice is independently generated)
      - Requests with non-deterministic sampling (temperature > 0, no seed)

    Usage::

        cache = ResponseCache()
        key = cache.hash_request(model, messages, params)
        hit = cache.get(key)
        if hit is not None:
            return hit
        result = await engine.generate(...)
        cache.put(key, result)
    """

    def __init__(
        self,
        ttl: float = 60.0,
        max_entries: int = 1024,
        max_memory_bytes: int = 64 * 1024 * 1024,
    ):
        self._ttl = ttl
        self._max_entries = max_entries
        self._max_memory = max_memory_bytes
        self._enabled = settings.get_bool("YUNSHU_RESPONSE_CACHE")
        self._entries: dict[str, _CacheEntry] = {}
        # OrderedDict for O(1) LRU: front = oldest, back = newest
        self._lru: OrderedDict[str, None] = OrderedDict()
        self._lock = asyncio.Lock()
        self._total_memory = 0
        _register_probe(self)

        # Stats
        self._hits = 0
        self._misses = 0
        self._evictions = 0
        self._stores = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @staticmethod
    def hash_request(
        model: str,
        messages: list[dict],
        **params: Any,
    ) -> str:
        """Compute a content-hash for a request.  Deterministic ordering."""
        payload = {
            "model": model,
            "messages": messages,
            "params": _sort_dict(params),
        }
        raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    async def get(self, request_hash: str) -> Any | None:
        """Return the cached response or None if not found / expired."""
        if not self._enabled:
            return None

        async with self._lock:
            entry = self._entries.get(request_hash)
            if entry is None:
                self._misses += 1
                return None

            # Check TTL
            if self._is_expired(entry):
                self._remove_entry(request_hash)
                self._misses += 1
                return None

            # Promote in LRU (move to end = most recently used)
            entry.last_accessed = time.monotonic()
            entry.access_count += 1
            self._lru.move_to_end(request_hash)

            self._hits += 1
            return entry.response

    async def put(self, request_hash: str, response: Any) -> bool:
        """Store a response in the cache.  Returns True if stored."""
        if not self._enabled:
            return False

        # Estimate size
        try:
            size = len(json.dumps(response, default=str).encode("utf-8"))
        except (TypeError, ValueError):
            size = 1024  # default estimate

        async with self._lock:
            if request_hash in self._entries:
                # Update existing entry — only evict for the net size increase
                old = self._entries[request_hash]
                net_increase = size - old.size_bytes
                if net_increase > 0:
                    await self._evict_if_needed(net_increase)
                # Re-fetch after eviction — the entry may have been evicted
                # as expired during _evict_if_needed (which yields control).
                old = cast(_CacheEntry, self._entries.get(request_hash))
                if old is None:
                    # Evicted — treat as new entry
                    entry = _CacheEntry(
                        key=request_hash,
                        response=response,
                        size_bytes=size,
                    )
                    self._entries[request_hash] = entry
                    self._lru[request_hash] = None
                    self._total_memory += size
                else:
                    self._total_memory -= old.size_bytes
                    old.response = response
                    old.created_at = time.monotonic()
                    old.last_accessed = time.monotonic()
                    old.size_bytes = size
                    self._total_memory += size
                    # Promote in LRU
                    self._lru.move_to_end(request_hash)
            else:
                # New entry — evict if necessary for full size
                await self._evict_if_needed(size)
                entry = _CacheEntry(
                    key=request_hash,
                    response=response,
                    size_bytes=size,
                )
                self._entries[request_hash] = entry
                self._lru[request_hash] = None
                self._total_memory += size

            self._stores += 1
            return True

    async def invalidate(self, pattern: str | None = None) -> int:
        """Invalidate cache entries.  If pattern is None, clears all.

        If pattern is a string, removes entries whose hash starts with
        the given prefix.  Returns the number of entries removed.
        """
        async with self._lock:
            if pattern is None:
                count = len(self._entries)
                self._entries.clear()
                self._lru.clear()
                self._total_memory = 0
                self._evictions += count
                return count

            to_remove = [k for k in self._entries if k.startswith(pattern)]
            for k in to_remove:
                self._remove_entry(k)
            self._evictions += len(to_remove)
            return len(to_remove)

    def get_stats(self) -> dict[str, Any]:
        # Snapshot counters to avoid torn reads during concurrent async updates.
        # Since asyncio.Lock is not reentrant and get_stats() may be called
        # from sync contexts (monitoring endpoints), we read directly.
        # In CPython, simple int attribute reads are atomic (GIL), so this
        # is safe for monitoring purposes — worst case is a slightly stale value.
        hits = self._hits
        misses = self._misses
        total = hits + misses
        return {
            "enabled": self._enabled,
            "hits": hits,
            "misses": misses,
            "hit_rate": (hits / total) if total > 0 else 0.0,
            "stores": self._stores,
            "evictions": self._evictions,
            "entries": len(self._entries),
            "memory_bytes": self._total_memory,
            "memory_limit_bytes": self._max_memory,
            "memory_utilization_pct": (
                self._total_memory / self._max_memory * 100
                if self._max_memory > 0
                else 0
            ),
        }

    def _is_expired(self, entry: _CacheEntry) -> bool:
        return (time.monotonic() - entry.created_at) > self._ttl

    def _remove_entry(self, key: str) -> None:
        """Remove an entry from the cache. Must be called under lock."""
        entry = self._entries.pop(key, None)
        if entry is not None:
            self._total_memory -= entry.size_bytes
        self._lru.pop(key, None)

    async def _evict_if_needed(self, incoming_size: int) -> int:
        """Evict LRU entries to make room. Must be called under lock.

        Returns the number of entries evicted.
        """
        evicted = 0

        # Evict expired entries first
        now = time.monotonic()
        expired = [
            k for k, e in self._entries.items() if (now - e.created_at) > self._ttl
        ]
        for k in expired:
            self._remove_entry(k)
            evicted += 1

        # Evict LRU until under limits
        while (
            len(self._entries) >= self._max_entries
            or (self._total_memory + incoming_size > self._max_memory)
        ) and self._lru:
            # popitem(last=False) pops the OLDEST (front) entry — O(1)
            oldest_key, _ = self._lru.popitem(last=False)
            # _remove_entry will try to pop from _lru again, but it's
            # already gone, so the pop(..., None) is a no-op.
            self._remove_entry(oldest_key)
            evicted += 1

        self._evictions += evicted
        return evicted


def _sort_dict(d: dict) -> dict:
    """Recursively sort a dictionary for deterministic hashing."""
    result: dict[Any, Any] = {}
    for k in sorted(d):
        v = d[k]
        if isinstance(v, dict):
            result[k] = _sort_dict(v)
        elif isinstance(v, list):
            result[k] = [_sort_dict(i) if isinstance(i, dict) else i for i in v]
        elif isinstance(v, tuple):
            result[k] = list(v)
        else:
            result[k] = v
    return result


_response_cache: ResponseCache | None = None


def get_response_cache() -> ResponseCache:
    """Get or create the global ResponseCache singleton."""
    global _response_cache
    if _response_cache is None:
        _response_cache = ResponseCache()
    return _response_cache
