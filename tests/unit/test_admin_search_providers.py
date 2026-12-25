"""The search providers page: catalog rows with licences, key/enabled state, health, a test query that never echoes a key."""

from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from yunshu_gateway.routers import admin_search
from yunshu_gateway.server_tools import catalog, metasearch
from yunshu_gateway.server_tools.search import (
    SearchError,
    SearchProvider,
    SearchResult,
    get_provider,
)


@pytest.fixture
def client(monkeypatch):
    for name in (
        "YUNSHU_WEB_SEARCH_DISABLED",
        "YUNSHU_BRAVE_API_KEY",
        "YUNSHU_WEB_MWMBL",
        "YUNSHU_WEB_DDG",
        "YUNSHU_WEB_SEARCH_PROVIDER",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(metasearch, "_health", {})
    monkeypatch.setattr(metasearch, "read_health", lambda: {})
    app = FastAPI()
    app.state.registry = registry()
    app.include_router(admin_search.router, prefix="/v1")
    return TestClient(app)


def rows(client):
    r = client.get("/v1/yunshu/search/providers")
    assert r.status_code == 200, r.text
    return {p["id"]: p for p in r.json()["providers"]}


def test_catalog_states(client, monkeypatch):
    p = rows(client)
    assert p["ddg_html"]["keyless"] and not p["ddg_html"]["active"]  # opt-in
    assert p["wttr_in"]["active"] and p["google_news"]["active"]
    assert p["wikipedia"]["active"] and "CC BY-SA" in p["wikipedia"]["licence"]
    # Mwmbl is an explicit opt-in: configured (keyless on) but not part of auto search
    assert p["mwmbl"]["configured"] and not p["mwmbl"]["active"]
    assert not p["brave"]["configured"] and not p["brave"]["active"]
    monkeypatch.setenv("YUNSHU_BRAVE_API_KEY", "k-secret-123")
    monkeypatch.setenv("YUNSHU_WEB_MWMBL", "1")
    monkeypatch.setenv("YUNSHU_WEB_DDG", "1")
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_DISABLED", "ddg_html")
    p = rows(client)
    assert p["brave"]["configured"] and p["brave"]["active"]
    assert p["mwmbl"]["active"]
    assert not p["ddg_html"]["enabled"] and not p["ddg_html"]["active"]
    assert "k-secret-123" not in client.get("/v1/yunshu/search/providers").text


def test_disabled_provider_leaves_auto_search(monkeypatch):
    monkeypatch.delenv("YUNSHU_WEB_SEARCH_PROVIDER", raising=False)
    names = lambda: [p.name for p in get_provider().providers]  # noqa: E731
    assert "ddg_html" not in names() and "wttr_in" in names()
    monkeypatch.setenv("YUNSHU_WEB_DDG", "1")
    assert "ddg_html" in names()
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_DISABLED", "ddg_html, mwmbl")
    assert "ddg_html" not in names() and "wikipedia" in names()


def test_health_is_shown(client, monkeypatch):
    monkeypatch.setenv("YUNSHU_WEB_DDG", "1")
    # the table is keyed by the provider and its key or address, not by the bare name
    metasearch._health[metasearch._identity(catalog.build_provider("ddg_html"))] = (
        metasearch.Health(
            requests=10,
            successes=7,
            latency_ms=812.0,
            last_error="too_many_requests",
        )
    )
    h = rows(client)["ddg_html"]["health"]
    assert h["success_rate"] == 0.7 and h["last_error"] == "too_many_requests"
    assert rows(client)["wikipedia"]["health"] is None


class _Fake(SearchProvider):
    name = "fake"

    def __init__(self, rows=None, error=None):
        self._rows, self._error = rows, error

    async def search(self, query, *, limit, client, **kw):
        if self._error:
            raise self._error
        return self._rows


def test_test_query_ok_error_and_unconfigured(client, monkeypatch):
    ok = _Fake([SearchResult("T", "https://e.example/a")])
    monkeypatch.setattr(catalog, "build_provider", lambda pid: ok)
    r = client.post(
        "/v1/yunshu/search/test", json={"provider": "wikipedia", "query": "q"}
    )
    assert r.json()["ok"] and r.json()["rows"] == [
        {"title": "T", "url": "https://e.example/a"}
    ]
    bad = _Fake(error=SearchError("too_many_requests", "x"))
    monkeypatch.setattr(catalog, "build_provider", lambda pid: bad)
    r = client.post(
        "/v1/yunshu/search/test", json={"provider": "ddg_html", "query": "q"}
    )
    assert not r.json()["ok"] and r.json()["error"] == "too_many_requests"
    monkeypatch.setattr(catalog, "build_provider", lambda pid: None)
    r = client.post("/v1/yunshu/search/test", json={"provider": "brave", "query": "q"})
    assert r.json()["error"] == "not_configured"
    assert (
        client.post("/v1/yunshu/search/test", json={"provider": "nope"}).status_code
        == 404
    )


def test_build_provider_needs_a_key(monkeypatch):
    monkeypatch.delenv("YUNSHU_BRAVE_API_KEY", raising=False)
    assert catalog.build_provider("brave") is None
    monkeypatch.setenv("YUNSHU_BRAVE_API_KEY", "k")
    assert catalog.build_provider("brave").name == "brave"
    assert catalog.build_provider("wikipedia").name == "wikipedia"


def test_wikipedia_edition_follows_the_query_script():
    from yunshu_gateway.server_tools.search import _query_language

    assert _query_language("台北天氣") == "zh"
    assert _query_language("東京 今日 天気 です") == "ja"
    assert _query_language("capital of France") == "en"


@pytest.mark.parametrize(
    ("said", "waits"),
    [("30", 30.0), ("999999999", 3600.0), ("inf", 3600.0), ("nan", None), ("-5", 0.0)],
)
def test_the_wait_a_site_asks_for_is_bounded(said, waits):
    import httpx

    from yunshu_gateway.server_tools.search import _retry_after

    got = _retry_after(httpx.Response(429, headers={"retry-after": said}))
    assert got == waits
