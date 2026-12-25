"""What a search source really said: the console tells a human check from a 429 from our own pause, a test by
hand asks the source and ends the pause, and a source that wants a human costs a search no waiting."""

from __future__ import annotations

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_engine import settings
from yunshu_gateway.routers import admin_search
from yunshu_gateway.server_tools import metasearch, search

PAGE = '<a class="result__a" href="https://example.org/doc">doc</a>'


@pytest.fixture(autouse=True)
def isolated(monkeypatch, tmp_path):
    settings.clear_overrides()
    for name in ("YUNSHU_WEB_SEARCH_DISABLED", "YUNSHU_SEARXNG_URL"):
        monkeypatch.delenv(name, raising=False)
    for name in search.PROVIDER_ORDER:
        monkeypatch.delenv(f"YUNSHU_{name.upper()}_API_KEY", raising=False)
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_PROVIDER", "auto")
    monkeypatch.setenv("YUNSHU_WEB_DDG", "1")
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_HEALTH_FILE", str(tmp_path / "h.json"))
    monkeypatch.setattr(metasearch, "_health", {})
    monkeypatch.setattr(admin_search, "_next_test", {})
    search.DuckDuckGo._next = search.DuckDuckGo._blocked_until = 0
    yield
    search.DuckDuckGo._next = search.DuckDuckGo._blocked_until = 0
    settings.clear_overrides()


@pytest.fixture
def web(monkeypatch):
    """The network: ``answers`` in order, then the last one again."""
    state = {"answers": [], "calls": 0}

    def handle(request):
        state["calls"] += 1
        a = state["answers"]
        status, text, headers = a.pop(0) if len(a) > 1 else a[0]
        return httpx.Response(status, text=text, headers=headers)

    real = httpx.AsyncClient

    def client(*args, **kwargs):
        kwargs["transport"] = httpx.MockTransport(handle)
        return real(*args, **kwargs)

    monkeypatch.setattr(admin_search.httpx, "AsyncClient", client)
    return state


@pytest.fixture
def api():
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(admin_search.router, prefix="/v1")
    return TestClient(app, client=("127.0.0.1", 1), base_url="http://127.0.0.1")


def run(api, provider="ddg_html"):
    return api.post("/v1/yunshu/search/test", json={"provider": provider}).json()


def row(api, provider="ddg_html"):
    rows = api.get("/v1/yunshu/search/providers").json()["providers"]
    return next(r for r in rows if r["id"] == provider)


@pytest.mark.parametrize(
    "provider,answer,reason,status,code",
    [
        ("ddg_html", (202, "anomaly", {}), "human_check", 202, "too_many_requests"),
        (
            "google_news",
            (429, "", {"retry-after": "7"}),
            "rate_limited",
            429,
            "too_many_requests",
        ),
        ("ddg_html", (200, "<p>new design</p>", {}), "layout", 200, "unavailable"),
        (
            "google_news",
            (200, "<html>consent</html>", {}),
            "layout",
            200,
            "unavailable",
        ),
    ],
)
def test_the_test_says_what_happened(api, web, provider, answer, reason, status, code):
    web["answers"] = [answer]
    got = run(api, provider)
    assert (got["reason"], got["status"], got["error"]) == (reason, status, code)
    if reason == "rate_limited":
        assert got["retry_after"] == 7
    shown = row(api, provider)["health"]
    assert shown["last_reason"] == reason and shown["last_status"] == status
    assert shown["last_test"] is True and not shown["requests"]


def test_a_test_by_hand_asks_again_and_a_success_ends_the_pause(api, web):
    web["answers"] = [(202, "anomaly", {}), (200, PAGE, {})]
    run(api)
    assert row(api)["health"]["backoff_seconds"] > 3000
    got = run(api)  # asked, although paused (at most one a second)
    assert got["ok"] and web["calls"] == 2
    assert row(api)["health"]["backoff_seconds"] == 0
    assert search.DuckDuckGo().paused() == 0


async def test_a_source_that_wants_a_human_is_skipped_without_waiting(monkeypatch):
    asked = []

    def handle(request):
        asked.append(request.url.host)
        if request.url.host == "html.duckduckgo.com":
            return httpx.Response(202, text="anomaly")
        return httpx.Response(
            200, json={"query": {"search": [{"title": "MLX", "snippet": "arrays"}]}}
        )

    monkeypatch.setenv("YUNSHU_WEB_SEARCH_CACHE_TTL", "0")
    monkeypatch.setenv("YUNSHU_WEB_RESEARCH", "0")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        for _ in range(3):
            _, rows = await search.run_search("MLX framework", client=client)
            assert rows
    assert asked.count("html.duckduckgo.com") == 1
    ddg = metasearch.health_of(search.DuckDuckGo())
    assert ddg["requests"] == 1 and ddg["backoff_seconds"] > 3000


async def test_a_search_with_only_that_source_still_fails_as_before(monkeypatch):
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_PROVIDER", "ddg_html")
    search.DuckDuckGo._blocked_until = 1e12
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200))
    ) as client:
        with pytest.raises(search.SearchError) as err:
            await search.run_search("MLX", client=client)
    assert err.value.code == "too_many_requests" and err.value.reason == "cooling_down"
