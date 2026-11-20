"""The search cache answers repeat queries from memory; TTL 0 sends every call to the backend (verify cells count backend hits)."""

import httpx

from yunshu_gateway.server_tools import search


async def _run(monkeypatch, ttl: str | None) -> int:
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_PROVIDER", "searxng")
    monkeypatch.setenv("YUNSHU_SEARXNG_URL", "http://127.0.0.1:1")
    if ttl is not None:
        monkeypatch.setenv("YUNSHU_WEB_SEARCH_CACHE_TTL", ttl)
    search.set_provider_for_tests(None)
    search._search_cache.clear()
    hits = []

    def handler(req):
        hits.append(1)
        return httpx.Response(
            200,
            json={
                "results": [
                    {"url": "https://example.org/a", "title": "t", "content": "c"}
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        for _ in range(2):
            await search.run_search(
                "weather in Paris", client=client, enrich_results=False
            )
    search._search_cache.clear()
    return len(hits)


async def test_default_caches_repeat_queries(monkeypatch):
    assert await _run(monkeypatch, None) == 1


async def test_ttl_zero_reaches_the_backend_every_time(monkeypatch):
    assert await _run(monkeypatch, "0") == 2
