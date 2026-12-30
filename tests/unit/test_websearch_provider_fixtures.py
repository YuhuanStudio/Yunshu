"""Frozen parser contracts: no network and no reliance on parser-generated fixtures."""

import json
from pathlib import Path

import httpx
import pytest

from yunshu_engine import settings
from yunshu_gateway.server_tools import search
from yunshu_gateway.server_tools.metasearch import Mwmbl

FIXTURES = json.loads(
    (
        Path(__file__).resolve().parents[1] / "fixtures/websearch/providers.json"
    ).read_text()
)


def _fresh_ddg(monkeypatch):
    """The provider's block and pacing clocks are class attributes: each test starts them at zero and they are put back."""
    for name in ("_blocked_until", "_next"):
        monkeypatch.setattr(search.DuckDuckGo, name, 0)


@pytest.mark.parametrize(
    "name",
    [
        "ddg_html",
        "wikipedia",
        "mwmbl",
        "brave",
        "serper",
        "exa",
        "tavily",
        "perplexity",
        "searxng",
    ],
)
async def test_provider_parser(name, monkeypatch):
    classes = {
        "ddg_html": search.DuckDuckGo,
        "wikipedia": search.Wikipedia,
        "mwmbl": Mwmbl,
        "brave": search.Brave,
        "serper": search.Serper,
        "exa": search.Exa,
        "tavily": search.Tavily,
        "perplexity": search.Perplexity,
        "searxng": search.SearXNG,
    }
    provider = (
        classes[name]()
        if name in ("ddg_html", "wikipedia", "mwmbl")
        else classes[name](
            "https://fixture.example" if name == "searxng" else "fixture-key"
        )
    )
    _fresh_ddg(monkeypatch)

    def reply(request):
        sample = FIXTURES[name]
        return (
            httpx.Response(sample["status"], text=sample["body"])
            if name == "ddg_html"
            else httpx.Response(200, json=sample)
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
        rows = await provider.search("guide", limit=5, client=client)
    assert len(rows) == 1 and rows[0].title == "Guide title"
    assert rows[0].snippet == "An exact answer." and rows[0].url.startswith("https://")


async def test_pushdown_and_cache_partition(monkeypatch, tmp_path):
    settings.set_override(
        "YUNSHU_WEB_SEARCH_HEALTH_FILE", str(tmp_path / "health.json")
    )
    captured = []

    def reply(request):
        captured.append(request)
        name = "serper" if request.url.host == "google.serper.dev" else "brave"
        sample = FIXTURES[name]
        if request.url.path.endswith("/news") and name == "serper":
            sample = {"news": sample["organic"]}
        if request.url.path.endswith("/news/search") and name == "brave":
            sample = sample["web"]
        return httpx.Response(200, json=sample)

    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            options = {
                "topic": "news",
                "time_range": "week",
                "language": "en",
                "safe_search": True,
            }
            for provider in (search.Brave("key"), search.Serper("key")):
                await provider.search(
                    "q",
                    limit=5,
                    client=client,
                    options=options,
                    user_location={"country": "tw"},
                )
        assert captured[0].url.path.endswith("/news/search")
        assert (
            captured[0].url.params["freshness"] == "pw"
            and captured[0].url.params["country"] == "tw"
        )
        body = json.loads(captured[1].content)
        assert (
            captured[1].url.path == "/news"
            and body["tbs"] == "qdr:w"
            and body["gl"] == "tw"
        )
    finally:
        settings.clear_overrides()


async def test_options_reach_tavily_and_perplexity(monkeypatch, tmp_path):
    """The options a caller builds must reach the provider it asks for, in that provider's own names."""
    settings.set_override(
        "YUNSHU_WEB_SEARCH_HEALTH_FILE", str(tmp_path / "health.json")
    )
    captured: list[httpx.Request] = []

    def reply(request):
        captured.append(request)
        name = "tavily" if request.url.host.endswith("tavily.com") else "perplexity"
        return httpx.Response(200, json=FIXTURES[name])

    async def run(options, user_location=None):
        captured.clear()
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as client:
            for provider in (search.Tavily("key"), search.Perplexity("key")):
                await provider.search(
                    "q",
                    limit=5,
                    client=client,
                    options=options,
                    user_location=user_location,
                )
        return [json.loads(c.content) for c in captured]

    try:
        tavily, perplexity = await run(
            {
                "topic": "news",
                "language": "en",
                "safe_search": True,
                "time_range": "week",
                "start_date": None,
                "end_date": None,
            },
            {"country": "tw"},
        )
        assert (
            tavily["topic"] == "news"
            and tavily["time_range"] == "week"
            and tavily["language"] == "en"
            and tavily["safe_search"] is True
        )
        assert (
            perplexity["search_recency_filter"] == "week"
            and perplexity["search_language_filter"] == ["en"]
            and perplexity["country"] == "TW"
        )

        tavily, perplexity = await run(
            {"start_date": "2026-01-02", "end_date": "2026-03-04", "time_range": None}
        )
        assert (
            tavily["start_date"] == "2026-01-02"
            and tavily["end_date"] == "2026-03-04"
            and "time_range" not in tavily
        )
        assert (
            perplexity["search_after_date_filter"] == "01/02/2026"
            and perplexity["search_before_date_filter"] == "03/04/2026"
            and "search_recency_filter" not in perplexity
        )
    finally:
        settings.clear_overrides()


async def test_ddg_legitimate_empty_is_distinct_from_parser_failure(monkeypatch):
    _fresh_ddg(monkeypatch)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, text="<p>No results found.</p>")
        )
    ) as client:
        assert await search.DuckDuckGo().search("q", limit=5, client=client) == []
    _fresh_ddg(monkeypatch)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, text="<html>Changed layout</html>")
        )
    ) as client:
        with pytest.raises(search.SearchError, match="layout"):
            await search.DuckDuckGo().search("q", limit=5, client=client)


def test_keyless_set_by_default_and_duckduckgo_is_opt_in(monkeypatch):
    # DuckDuckGo was on by default (user decision 2026-11-09). Measured 2026-12-14 it answers a 202 bot challenge to every
    # request from the test host, so it is opt-in (YUNSHU_WEB_DDG) and the live-data sources join the keyless set.
    assert settings.REGISTRY["YUNSHU_WEB_KEYLESS"].default is True
    assert settings.REGISTRY["YUNSHU_WEB_DDG"].default is False
    assert settings.REGISTRY["YUNSHU_WEB_SEARCH_PROVIDER"].default == "auto"
    settings.clear_overrides()
    for name in (
        "YUNSHU_WEB_SEARCH_PROVIDER",
        "YUNSHU_WEB_KEYLESS",
        "YUNSHU_WEB_DDG",
        "YUNSHU_SEARXNG_URL",
        *(f"YUNSHU_{n.upper()}_API_KEY" for n in search.PROVIDER_ORDER),
    ):
        monkeypatch.delenv(name, raising=False)
    search.set_provider_for_tests(None)
    try:
        names = {p.name for p in search.get_provider().providers}
        assert names == {"wikipedia", "wttr_in", "google_news"}
        monkeypatch.setenv("YUNSHU_WEB_DDG", "1")
        assert "ddg_html" in {p.name for p in search.get_provider().providers}
    finally:
        search.set_provider_for_tests(None)


def test_mwmbl_is_explicit_opt_in(monkeypatch):
    search.set_provider_for_tests(None)
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setenv("YUNSHU_WEB_KEYLESS", "1")
    monkeypatch.setenv("YUNSHU_WEB_MWMBL", "0")
    assert "mwmbl" not in {
        provider.name for provider in search.get_provider().providers
    }
    monkeypatch.setenv("YUNSHU_WEB_MWMBL", "1")
    assert "mwmbl" in {provider.name for provider in search.get_provider().providers}
    monkeypatch.setenv("YUNSHU_WEB_MWMBL", "0")
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_PROVIDER", "mwmbl")
    assert search.get_provider().name == "mwmbl"


async def test_metasearch_returns_after_first_rows_plus_grace(tmp_path, monkeypatch):
    import asyncio
    import time

    import httpx

    from yunshu_gateway.server_tools import metasearch as ms
    from yunshu_gateway.server_tools.search import SearchProvider, SearchResult

    monkeypatch.setenv("YUNSHU_WEB_SEARCH_HEALTH_FILE", str(tmp_path / "h.json"))
    ms._health.clear()

    class Fast(SearchProvider):
        name = "fast_fake"

        async def search(self, query, *, limit, client, **kw):
            await asyncio.sleep(0.01)
            return [SearchResult("a", "https://a.example/", "alpha")]

    class Slow(SearchProvider):
        name = "slow_fake"

        async def search(self, query, *, limit, client, **kw):
            await asyncio.sleep(5)
            return [SearchResult("b", "https://b.example/", "beta")]

    chain = ms.Metasearch([Fast(), Slow()])
    async with httpx.AsyncClient() as client:
        t0 = time.perf_counter()
        rows = await chain.search(
            "q", limit=5, client=client, options={"serp_grace": 0.05}
        )
    assert time.perf_counter() - t0 < 4.0  # the slow one sleeps 5 s
    assert [r.url for r in rows] == ["https://a.example/"]
    slow = [h for k, h in ms._health.items() if k.startswith("slow_fake")][0]
    assert slow.consecutive_failures == 0 and not slow.probing


async def test_metasearch_default_deadline_survives_a_cold_connection(
    tmp_path, monkeypatch
):
    """12-14 production: at a 1 s cap, DDG and Wikipedia both timed out on a cold connection and web_search
    failed. Providers answering in 1.2 s must still return rows under the default cap."""
    import asyncio

    import httpx

    from yunshu_gateway.server_tools import metasearch as ms
    from yunshu_gateway.server_tools.search import SearchProvider, SearchResult

    monkeypatch.setenv("YUNSHU_WEB_SEARCH_HEALTH_FILE", str(tmp_path / "h.json"))
    ms._health.clear()

    class Cold(SearchProvider):
        name = "cold_fake"

        async def search(self, query, *, limit, client, **kw):
            await asyncio.sleep(1.2)
            return [SearchResult("a", "https://a.example/", "alpha")]

    async with httpx.AsyncClient() as client:
        rows = await ms.Metasearch([Cold()]).search(
            "q", limit=5, client=client, options={"serp_grace": 0.4}
        )
    assert [r.url for r in rows] == ["https://a.example/"]
