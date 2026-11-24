"""Unit tests for yunshu_gateway.response_cache."""

import os
import time

import pytest

from yunshu_gateway.response_cache import ResponseCache, get_response_cache

# ── ResponseCache Tests ─────────────────────────────────────────────────


class TestResponseCache:
    """Tests for ResponseCache — content-hash request dedup."""

    def test_hash_request_deterministic(self):
        """Same input produces same hash."""
        h1 = ResponseCache.hash_request("gpt-4", [{"role": "user", "content": "hi"}])
        h2 = ResponseCache.hash_request("gpt-4", [{"role": "user", "content": "hi"}])
        assert h1 == h2
        assert isinstance(h1, str)
        assert len(h1) == 64  # SHA-256 hex

    def test_hash_request_different_content(self):
        """Different messages produce different hashes."""
        h1 = ResponseCache.hash_request("gpt-4", [{"role": "user", "content": "hi"}])
        h2 = ResponseCache.hash_request("gpt-4", [{"role": "user", "content": "bye"}])
        assert h1 != h2

    def test_hash_request_different_model(self):
        """Different model produces different hash."""
        h1 = ResponseCache.hash_request("gpt-4", [{"role": "user", "content": "hi"}])
        h2 = ResponseCache.hash_request("llama-3", [{"role": "user", "content": "hi"}])
        assert h1 != h2

    def test_hash_request_distinguishes_output_affecting_params(self):
        """logprobs / logit_bias / xtc must change the key :
        a logprobs request must not collide with a plain one and get served a
        cached response that lacks logprobs."""
        base = ("gpt-4", "hi")
        h_plain = ResponseCache.hash_request(*base, max_tokens=10)
        h_lp = ResponseCache.hash_request(
            *base, max_tokens=10, logprobs=True, top_logprobs=2
        )
        h_bias = ResponseCache.hash_request(
            *base, max_tokens=10, logit_bias=str({1: 5.0})
        )
        h_xtc = ResponseCache.hash_request(*base, max_tokens=10, xtc_probability=0.3)
        assert h_lp != h_plain
        assert h_bias != h_plain
        assert h_xtc != h_plain

    def test_hash_request_with_params(self):
        """Extra params are included in the hash."""
        h1 = ResponseCache.hash_request(
            "gpt-4", [{"role": "user", "content": "hi"}], temperature=0.7
        )
        h2 = ResponseCache.hash_request(
            "gpt-4", [{"role": "user", "content": "hi"}], temperature=0.9
        )
        assert h1 != h2

    def test_hash_request_param_order_invariant(self):
        """Parameter order does not affect the hash."""
        h1 = ResponseCache.hash_request("m", [], a=1, b=2)
        h2 = ResponseCache.hash_request("m", [], b=2, a=1)
        assert h1 == h2

    def test_cache_disabled_by_default(self):
        cache = ResponseCache()
        assert cache.enabled is False

    def test_cache_enabled_with_env(self):
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache()
            assert cache.enabled is True
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_get_returns_none_when_disabled(self):
        cache = ResponseCache()
        h = cache.hash_request("m", [])
        assert await cache.get(h) is None

    @pytest.mark.asyncio
    async def test_put_returns_false_when_disabled(self):
        cache = ResponseCache()
        h = cache.hash_request("m", [])
        assert await cache.put(h, {"text": "hi"}) is False

    @pytest.mark.asyncio
    async def test_cache_hit_and_miss(self):
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache()
            h = cache.hash_request("gpt-4", [{"role": "user", "content": "hi"}])

            # Miss
            result = await cache.get(h)
            assert result is None
            stats = cache.get_stats()
            assert stats["misses"] == 1

            # Store
            await cache.put(h, {"choices": [{"text": "hello"}]})
            stats = cache.get_stats()
            assert stats["stores"] == 1

            # Hit
            result = await cache.get(h)
            assert result == {"choices": [{"text": "hello"}]}
            stats = cache.get_stats()
            assert stats["hits"] == 1
            assert stats["hit_rate"] == 0.5  # 1 hit / 2 total
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_cache_ttl_expiry(self):
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache(ttl=0.05)  # 50ms TTL
            h = cache.hash_request("m", [])

            await cache.put(h, "cached_data")
            assert await cache.get(h) == "cached_data"

            time.sleep(0.1)  # Wait for TTL to expire
            assert await cache.get(h) is None
            stats = cache.get_stats()
            assert stats["misses"] == 1  # The second get was a miss
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_invalidate_all(self):
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache()
            for i in range(10):
                h = cache.hash_request("m", [{"i": i}])
                await cache.put(h, f"result-{i}")

            assert cache.get_stats()["entries"] == 10
            removed = await cache.invalidate()
            assert removed == 10
            assert cache.get_stats()["entries"] == 0
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_invalidate_by_prefix(self):
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache()
            h1 = cache.hash_request("m", [{"i": 1}])
            h2 = cache.hash_request("m", [{"i": 2}])
            await cache.put(h1, "r1")
            await cache.put(h2, "r2")

            # Invalidate by first 4 chars of h1
            prefix = h1[:4]
            removed = await cache.invalidate(prefix)
            assert removed >= 1  # At least h1 matches
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_lru_eviction_on_max_entries(self):
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache(max_entries=3)
            hashes = []
            for i in range(5):
                h = cache.hash_request("m", [{"i": i}])
                hashes.append(h)
                await cache.put(h, f"result-{i}")

            # Only 3 entries should remain
            stats = cache.get_stats()
            assert stats["entries"] <= 3
            assert stats["evictions"] >= 2
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_lru_evicts_oldest_first(self):
        """Verify that LRU evicts the least recently accessed entry."""
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache(max_entries=3)
            h1 = cache.hash_request("m", [{"i": 1}])
            h2 = cache.hash_request("m", [{"i": 2}])
            h3 = cache.hash_request("m", [{"i": 3}])
            h4 = cache.hash_request("m", [{"i": 4}])

            await cache.put(h1, "r1")
            await cache.put(h2, "r2")
            await cache.put(h3, "r3")

            # Access h1 to promote it (make h2 the LRU)
            await cache.get(h1)

            # Insert h4 — should evict h2 (oldest untouched)
            await cache.put(h4, "r4")

            assert await cache.get(h1) == "r1"  # Still present (was accessed)
            assert await cache.get(h2) is None  # Evicted (was LRU)
            assert await cache.get(h3) == "r3"  # Still present
            assert await cache.get(h4) == "r4"  # Just inserted
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_stats_reflect_operations(self):
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache()
            h = cache.hash_request("m", [])

            await cache.get(h)  # miss
            await cache.put(h, "r")  # store
            await cache.get(h)  # hit
            await cache.invalidate()  # eviction

            stats = cache.get_stats()
            assert stats["enabled"] is True
            assert stats["hits"] == 1
            assert stats["misses"] == 1
            assert stats["stores"] == 1
            assert stats["evictions"] == 1
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_put_updates_existing_entry(self):
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache()
            h = cache.hash_request("m", [])

            await cache.put(h, "old_value")
            await cache.put(h, "new_value")

            assert await cache.get(h) == "new_value"
            stats = cache.get_stats()
            assert stats["entries"] == 1
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_lru_uses_ordered_dict_o1(self):
        """Verify that the LRU uses OrderedDict for O(1) operations."""
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache()
            assert hasattr(cache._lru, "move_to_end")
            assert hasattr(cache._lru, "popitem")
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_large_cache_lru_performance(self):
        """Verify LRU performance is reasonable with 1000+ entries."""
        import time as _time

        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            cache = ResponseCache(max_entries=2000)

            # Insert 1000 entries
            hashes = []
            for i in range(1000):
                h = cache.hash_request("m", [{"i": i}])
                hashes.append(h)
                await cache.put(h, f"result-{i}")

            # Access all entries (LRU promotion)
            t0 = _time.monotonic()
            for h in hashes:
                await cache.get(h)
            elapsed = _time.monotonic() - t0

            # Should be fast — O(1) per operation, not O(n)
            assert elapsed < 2.0, f"LRU promotion took {elapsed:.3f}s for 1000 entries"
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old

    @pytest.mark.asyncio
    async def test_memory_based_eviction(self):
        """Cache evicts entries when memory limit is exceeded."""
        old = os.environ.get("YUNSHU_RESPONSE_CACHE")
        try:
            os.environ["YUNSHU_RESPONSE_CACHE"] = "1"
            # 1KB memory limit
            cache = ResponseCache(max_entries=100, max_memory_bytes=256)

            # Each entry is ~100+ bytes
            for i in range(20):
                h = cache.hash_request("m", [{"i": i}])
                await cache.put(h, "x" * 100)

            stats = cache.get_stats()
            assert stats["memory_bytes"] <= 256
            assert stats["evictions"] > 0
        finally:
            if old is None:
                os.environ.pop("YUNSHU_RESPONSE_CACHE", None)
            else:
                os.environ["YUNSHU_RESPONSE_CACHE"] = old


# ── Module Singleton Tests ──────────────────────────────────────────────


class TestModuleSingletons:
    """Tests for module-level singleton accessors."""



    def test_get_response_cache(self):
        cache = get_response_cache()
        assert isinstance(cache, ResponseCache)
        assert get_response_cache() is cache
