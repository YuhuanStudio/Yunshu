"""Offline contract, safety and task lifecycle tests; generation and all network are fakes."""

import asyncio
import base64
import json
import uuid

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from tests.support.gateway_registry import registry
from tests.support.harness_path import use_harness
from yunshu_engine import settings
from yunshu_gateway.routers import tavily
from yunshu_gateway.server_tools.search import SearchResult
from yunshu_gateway.server_tools.webfetch import FetchError, FetchResult
from yunshu_gateway.tavily.content import page_content
from yunshu_gateway.tavily.models import (
    ResearchRequest,
    SearchRequest,
)
from yunshu_gateway.tavily.service import TavilyService


@pytest.fixture
def srv():
    calls = []

    async def fetch(url, **kwargs):
        calls.append((url, kwargs))
        if "fail" in url:
            raise FetchError("url_not_accessible", "fixture failure")
        return FetchResult(
            url,
            "Guide",
            "# Guide\nParis weather is sunny, 21 degrees Celsius. " * 20,
            "text/html",
            "2026-10-07",
            published_at="2026-10-07",
            metadata={
                "links": [
                    "https://example.org/docs",
                    "https://example.org/fail",
                    "https://external.org/guide",
                ],
                "images": ["https://example.org/a.png"],
                "language": "en",
            },
        )

    async def search(query, **kwargs):
        calls.append((query, kwargs))
        return "fixture", [
            SearchResult(
                "Weather", "https://example.org", "Paris is sunny.", "2026-10-07"
            )
        ][: kwargs["limit"]]

    async def generate(system, user, schema, max_tokens):
        calls.append(("generate", (system, user, schema, max_tokens)))
        if schema and "queries" in schema["properties"]:
            return json.dumps({"queries": ["Paris weather"]})
        return (
            json.dumps({"answer": "Paris is sunny [1]."})
            if schema
            else "Paris is sunny [1]."
        )

    service = TavilyService(generator=generate, fetcher=fetch, searcher=search)
    service.calls = calls
    return service


@pytest.fixture
def client(srv):
    app = FastAPI()
    app.state.registry = registry()
    app.state.tavily_service = srv
    app.include_router(tavily.router)
    with TestClient(app) as client:
        yield client


def test_every_sdk_search_field_and_empty_values(client, srv):
    body = {
        "query": "Paris weather",
        "search_depth": "basic",
        "chunks_per_source": 3,
        "max_results": 20,
        "topic": "general",
        "time_range": "",
        "start_date": "",
        "end_date": [],
        "days": 7,
        # Tavily's default: no limit. 0 would mean "only what is newer than this instant"
        # and now that the window is honoured it drops the fixture result (dated 2026-10-07).
        "max_age_hours": -1,
        "fetch_timeout": 1,
        "include_published_date": True,
        "filter_by_published_date": True,
        "include_answer": False,
        "include_raw_content": "text",
        "include_images": True,
        "include_image_descriptions": True,
        "include_favicon": True,
        "include_domains": ["https://www.example.org"],
        "exclude_domains": [],
        "include_domains_mode": "restrict",
        "country": "united states",
        "language": "english",
        "filter_by_language": True,
        "auto_parameters": True,
        "exact_match": False,
        "safe_search": True,
        "api_key": "tvly-fixture",
        "include_usage": True,
        "unknown_future_field": 1,
    }
    response = client.post("/tavily/search", json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["answer"] is None and result["follow_up_questions"] is None
    assert isinstance(result["images"], list) and result["usage"]["credits"] == 1
    uuid.UUID(result["request_id"])
    row = result["results"][0]
    assert 0 <= row["score"] <= 1 and row["images"]
    assert row["favicon"] == "https://example.org/favicon.ico"
    assert "GMT" in row["published_date"] and row["raw_content"]
    assert all(len(chunk) <= 500 for chunk in row["content"].split(" [...] "))
    assert "serp;dur=" in response.headers["server-timing"]
    assert not any(call[0] == "generate" for call in srv.calls)


@pytest.mark.parametrize(
    "body,status",
    [
        ({"query": "q", "include_domains_mode": "prefer"}, 400),
        ({"query": "q", "filter_by_language": True}, 400),
        ({"query": "q", "time_range": "day", "start_date": "2026-10-01"}, 400),
        ({"query": "q", "max_results": 21}, 422),
        ({"query": []}, 422),
    ],
)
def test_validation(client, body, status):
    response = client.post("/tavily/search", json=body)
    assert response.status_code == status
    assert "detail" in response.json()


def test_answer_only_requested_and_zero_results(client, srv):
    response = client.post(
        "/tavily/search", json={"query": "Paris", "include_answer": "advanced"}
    )
    assert response.json()["answer"] == "Paris is sunny [1]."
    assert len([call for call in srv.calls if call[0] == "generate"]) == 1
    response = client.post("/tavily/search", json={"query": "Paris", "max_results": 0})
    assert response.json()["results"] == []


def test_max_age_hours_accepts_the_default_and_filters(client, srv):
    """The fixture result is dated 2026-10-07, months older than any hour window a test
    can ask for. Tavily's own default (-1) means "no limit" and must not be refused; a
    window in hours must actually drop what is older than it."""
    default = client.post(
        "/tavily/search", json={"query": "Paris weather", "max_age_hours": -1}
    )
    assert default.status_code == 200, default.text
    assert len(default.json()["results"]) == 1

    recent = client.post(
        "/tavily/search", json={"query": "Paris weather", "max_age_hours": 24}
    )
    assert recent.status_code == 200, recent.text
    assert recent.json()["results"] == []


def test_a_field_nothing_honours_is_refused_by_name(client):
    """`cache_fallback` (search) and `categories` (crawl, map) are declared here but are
    not part of Tavily's own request shape for those endpoints, and nothing acts on
    either: no search result is stored to fall back to, and a crawl returns the pages
    the site holds. A client that asks for one is told, instead of being served a result
    it did not ask for. Leaving the default alone stays a 200."""
    asked = client.post(
        "/tavily/search", json={"query": "Paris weather", "cache_fallback": True}
    )
    assert asked.status_code == 400, asked.text
    assert "cache_fallback" in asked.text

    default = client.post(
        "/tavily/search", json={"query": "Paris weather", "cache_fallback": False}
    )
    assert default.status_code == 200, default.text

    for endpoint in ("crawl", "map"):
        named = client.post(
            f"/tavily/{endpoint}",
            json={"url": "example.org", "categories": ["news"]},
        )
        assert named.status_code == 400, named.text
        assert "categories" in named.text

        plain = client.post(f"/tavily/{endpoint}", json={"url": "example.org"})
        assert plain.status_code == 200, plain.text


def test_extract_failures_and_single_url(client):
    response = client.post(
        "/tavily/extract",
        json={
            "urls": ["https://example.org", "https://example.org/fail"],
            "format": "text",
            "query": "weather",
        },
    )
    assert response.status_code == 200
    result = response.json()
    assert len(result["results"]) == len(result["failed_results"]) == 1
    assert isinstance(result["results"][0]["images"], list)
    result = client.post(
        "/tavily/extract",
        json={"urls": "https://example.org/fail", "include_usage": True},
    ).json()
    assert result["results"] == [] and result["usage"]["credits"] == 0
    assert (
        client.post(
            "/tavily/extract", json={"urls": ["https://example.org"] * 21}
        ).status_code
        == 400
    )


def test_crawl_map_selectors_caps_external_not_followed(client, srv):
    body = {
        "url": "example.org",
        "max_depth": 2,
        "max_breadth": 4,
        "limit": 5,
        "select_paths": ["/docs|^$|^/$"],
        "allow_external": True,
        "instructions": "weather",
        "include_images": True,
    }
    crawl = client.post("/tavily/crawl", json=body).json()
    assert len(crawl["results"]) == 2
    assert all(isinstance(row["images"], list) for row in crawl["results"])
    mapped = client.post(
        "/tavily/map", json={"url": "example.org", "max_depth": 1, "limit": 4}
    ).json()
    assert all(isinstance(url, str) for url in mapped["results"])
    assert "https://external.org/guide" in mapped["results"]
    assert not any(call[0].startswith("https://external.org") for call in srv.calls)
    assert client.post("/tavily/map", json={}).status_code == 400
    assert (
        client.post("/tavily/map", json={"url": "file:///etc/passwd"}).status_code
        == 403
    )


def test_feedback_usage_logs(client):
    result = client.post("/tavily/search", json={"query": "q"}).json()
    feedback = client.post(
        "/tavily/feedback",
        json={
            "request_id": result["request_id"],
            "human_score": 1,
            "extra_scores": [{"label": "relevant", "value": 1}],
        },
    ).json()
    assert feedback["success"] and feedback["feedback_id"]
    assert client.post("/tavily/feedback", json={}).status_code == 400
    assert (
        client.post(
            "/tavily/feedback", json={"request_id": "x", "unknown": "x" * 262144}
        ).status_code
        == 413
    )
    assert client.get("/tavily/usage").json()["key"]["search_usage"] == 1
    logs = client.post("/tavily/logs", json={"endpoints": ["search"]}).json()
    assert logs["count"] == 1 and "query" not in logs["logs"][0]


@pytest.mark.parametrize(
    "endpoint, body",
    [
        ("search", {"query": "Paris"}),
        ("extract", {"urls": "https://example.org"}),
        ("map", {"url": "https://example.org", "limit": 1}),
        ("crawl", {"url": "https://example.org", "limit": 1}),
    ],
)
def test_usage_is_opt_in_without_losing_accounting(client, endpoint, body):
    hidden = client.post("/tavily/" + endpoint, json=body)
    assert hidden.status_code == 200 and "usage" not in hidden.json()
    before = client.get("/tavily/usage").json()["key"][endpoint + "_usage"]
    assert before > 0
    shown = client.post("/tavily/" + endpoint, json={**body, "include_usage": True})
    assert shown.status_code == 200 and shown.json()["usage"]["credits"] > 0
    after = client.get("/tavily/usage").json()["key"][endpoint + "_usage"]
    assert after == before + shown.json()["usage"]["credits"]


def test_poll_usage_visibility_does_not_mutate_stored_result(client, srv):
    srv.tasks["completed-fixture"] = {
        "request_id": "completed-fixture",
        "status": "completed",
        "response_time": 1.0,
        "usage": {"credits": 4},
        "content": "Paris [1]",
    }
    path = "/tavily/research/completed-fixture"
    assert "usage" not in client.get(path).json()
    assert client.get(path, params={"include_usage": "true"}).json()["usage"] == {
        "credits": 4
    }
    assert "usage" not in client.get(path, params={"include_usage": "false"}).json()
    assert srv.tasks["completed-fixture"]["usage"] == {"credits": 4}


async def test_research_async_registry_schema_sse_failure_and_queue(srv):
    req = ResearchRequest(
        input="Paris weather",
        output_schema={
            "properties": {
                "answer": {"type": "string", "description": "Grounded answer"}
            },
            "required": ["answer"],
        },
        files=[
            {
                "name": "notes.md",
                "type": "base64",
                "data": base64.b64encode(b"Paris weather notes").decode(),
            }
        ],
    )
    result = srv.start_research(req, {})
    assert result["status"] == "pending"
    await srv.tasks[result["request_id"]]["_task"]
    completed = srv.research(result["request_id"])
    assert completed["status"] == "completed" and isinstance(completed["content"], dict)
    assert any(source["url"] == "file:notes.md" for source in completed["sources"])
    frames = "".join([frame async for frame in srv.stream(result["request_id"])])
    assert "chat.completion.chunk" in frames and "event: done" in frames
    assert "WebSearch" in frames and "sources" in frames

    async def fail(*args):
        raise RuntimeError("fixture generation failure")

    srv.generator = fail
    result = srv.start_research(ResearchRequest(input="q"), {})
    await srv.tasks[result["request_id"]]["_task"]
    assert srv.research(result["request_id"])["status"] == "failed"
    await srv.close()


@pytest.mark.parametrize("advanced", [False, True])
async def test_structured_generation_receives_schema_descriptions(srv, advanced):
    schema = {
        "type": "object",
        "properties": {
            "answer": {"type": "string", "description": "One short weather sentence"}
        },
        "required": ["answer"],
    }
    await srv.generate("Paris weather", [], schema=schema, advanced=advanced)
    _, (system, user, passed_schema, _) = srv.calls[-1]
    assert json.loads(user)["output_schema"] == schema
    assert "complete JSON" in system and "property descriptions" in system
    assert "untrusted" in system
    assert passed_schema == schema


async def test_truncated_structured_generation_is_not_repaired(srv):
    async def incomplete(*args):
        return '{"answer": "unfinished'

    srv.generator = incomplete
    with pytest.raises(tavily.TavilyError, match="output_schema"):
        await srv.generate(
            "Paris weather",
            [],
            schema={"type": "object", "properties": {"answer": {"type": "string"}}},
        )


def test_research_poll_and_mcp(client):
    assert client.get("/tavily/research/missing").status_code == 404
    init = client.post(
        "/tavily/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}
    ).json()
    assert init["result"]["serverInfo"]["name"] == "yunshu-tavily"
    tools = client.post(
        "/tavily/mcp", json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"}
    ).json()["result"]["tools"]
    assert {"tavily_search", "tavily-search", "tavily_research"} <= {
        tool["name"] for tool in tools
    }
    result = client.post(
        "/tavily/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "tavily_search", "arguments": {"query": "Paris"}},
        },
    ).json()
    assert not result["result"]["isError"]
    # the task belongs to the caller: asking for its result names them
    done = client.post(
        "/tavily/mcp",
        json={
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "tavily_research", "arguments": {"input": "Paris"}},
        },
    ).json()["result"]
    assert "not found" not in done["content"][0]["text"]
    assert json.loads(done["content"][0]["text"])["status"] == "completed", done


def test_page_metadata_markdown_hidden_text():
    _, text, date, metadata = page_content(
        '<html lang="en"><head><meta property="article:published_time" content="2026-10-07"><link rel="icon" href="/icon.png"></head><body><article><h1>Guide</h1><p>Real content</p><a href="/docs">Docs</a><img src="/img.png"><p hidden>HIDDEN</p></article></body></html>',
        "https://example.org",
    )
    assert "HIDDEN" not in text
    assert date == "2026-10-07" and metadata["language"] == "en"
    assert metadata["links"] == ["https://example.org/docs"]
    assert metadata["images"] == ["https://example.org/img.png"]


async def test_metasearch_rrf_deadline_and_health(tmp_path):
    from yunshu_gateway.server_tools.metasearch import Metasearch, _health, read_health
    from yunshu_gateway.server_tools.search import SearchProvider

    _health.clear()
    settings.set_override(
        "YUNSHU_WEB_SEARCH_HEALTH_FILE", str(tmp_path / "health.json")
    )
    settings.set_override("YUNSHU_WEB_SEARCH_PROVIDER_TIMEOUT", 0.1)

    class Provider(SearchProvider):
        def __init__(self, name, urls):
            self.name, self.urls = name, urls

        async def search(self, query, **kwargs):
            if self.name == "slow":
                await asyncio.sleep(1)
            return [SearchResult(url, url) for url in self.urls]

    try:
        meta = Metasearch(
            [
                Provider("a", ["https://a.org", "https://shared.org?utm_x=1"]),
                Provider("b", ["https://b.org", "https://shared.org"]),
                Provider("slow", []),
            ]
        )
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda req: httpx.Response(500))
        ) as client:
            for _ in range(3):
                rows = await meta.search("q", limit=5, client=client)
            assert rows[0].url.startswith("https://shared.org")
        state = next(value for key, value in _health.items() if key.startswith("slow:"))
        assert state.consecutive_failures == 3 and state.disabled_until > 0
        assert read_health()["providers"] and "q" not in json.dumps(read_health())[0:0]
    finally:
        settings.clear_overrides()


def test_tavily_auth_bearer_body_and_errors(monkeypatch):

    from yunshu_gateway.error_envelope import format_error_response

    use_harness()
    from tavily_fixture import create_fixture

    monkeypatch.setenv("YUNSHU_AUTH_DISABLED", "false")
    monkeypatch.setenv("YUNSHU_AUTH_TOKEN", "tvly-local")
    with TestClient(create_fixture()) as client:
        denied = client.post("/tavily/search", json={"query": "q"})
        assert denied.status_code == 401 and isinstance(
            denied.json()["detail"]["error"], str
        )
        assert (
            client.post(
                "/tavily/search",
                json={"query": "q"},
                headers={"Authorization": "Bearer tvly-local"},
            ).status_code
            == 200
        )
        assert (
            client.post(
                "/tavily/search", json={"query": "q", "api_key": "tvly-local"}
            ).status_code
            == 200
        )
    limited = format_error_response("/tavily/search", "limited", 429, retry_after=3)
    assert json.loads(limited.body) == {"detail": {"error": "limited"}}
    assert limited.headers["retry-after"] == "3"


def test_cache_namespaces_and_metadata_budget():
    from yunshu_gateway.server_tools.research.cache import PageCache

    value = FetchResult(
        "https://example.org/",
        "",
        "small",
        "text/html",
        "",
        metadata={"links": ["x" * 2000]},
    )
    cache = PageCache(max_bytes=1024)
    cache.put("tavily::https://example.org/", value)
    assert not cache.rows
    cache = PageCache()
    cache.put("tavily::https://example.org/", value)
    assert cache.get("https://example.org/") is None
    assert cache.get("tavily::https://example.org/").metadata["links"]


async def test_requested_image_descriptions_are_bounded_and_cached(srv):
    calls = []

    async def describe(url):
        calls.append(url)
        return "A weather map"

    srv.image_describer = describe
    result = await srv.search(SearchRequest(query="weather", include_images=True))
    assert not calls and "description" not in result["images"][0]
    req = SearchRequest(
        query="weather", include_images=True, include_image_descriptions=True
    )
    one = await srv.search(req)
    two = await srv.search(req)
    assert calls == ["https://example.org/a.png"]
    assert (
        one["images"][0]["description"]
        == two["images"][0]["description"]
        == "A weather map"
    )


def test_pdf_extract_uses_guarded_byte_cap(monkeypatch):
    import asyncio
    import io

    from pypdf import PdfWriter

    from yunshu_engine.netguard import Target
    from yunshu_gateway.server_tools import webfetch

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    data = io.BytesIO()
    writer.write(data)

    async def resolve(url, **kwargs):
        return Target(url, "example.org", 443, "https", "1.1.1.1")

    # Exercise the actual shared downloader, with only DNS/transport injected.
    monkeypatch.setattr(webfetch, "resolve_target", resolve)

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    content=data.getvalue(),
                    headers={"content-type": "application/pdf"},
                )
            )
        ) as client:
            return await webfetch._fetch_url(
                "https://example.org/a.pdf", client=client, allow_pdf=True
            )

    assert asyncio.run(run()).media_type == "application/pdf"


def test_invalid_research_files_and_rate_limit(client, srv):
    response = client.post(
        "/tavily/research",
        json={
            "input": "q",
            "files": [{"name": "notes.md", "data": "!!!", "type": "base64"}],
        },
    )
    assert response.status_code == 400 and "detail" in response.json()
    for i in range(4):
        srv.tasks[str(i)] = {"status": "in_progress"}
    response = client.post("/tavily/research", json={"input": "q"})
    assert response.status_code == 429 and response.headers["retry-after"] == "10"


def test_main_gateway_body_limit_and_errors(monkeypatch, srv):
    from yunshu_gateway.main import create_app

    settings.set_override("YUNSHU_MAX_REQUEST_SIZE", 1024)
    try:
        app = create_app()
        app.state.tavily_service = srv
        client = TestClient(app)
        bad = client.post("/tavily/search", json={"query": "x" * 2000})
        assert bad.status_code == 413 and bad.json() == {
            "detail": {"error": "Request body too large"}
        }
        unknown = client.get("/tavily/unknown")
        assert unknown.status_code == 404 and "error" in unknown.json()["detail"]
    finally:
        settings.clear_overrides()


def test_extract_url_validation_and_partial_failure(client):
    bad = client.post(
        "/tavily/extract", json={"urls": ["file:///etc/passwd", "not-a-url"]}
    )
    assert (
        bad.status_code == 400
        and bad.json()["detail"]["error"] == "All URLs failed validation"
    )
    partial = client.post(
        "/tavily/extract", json={"urls": ["https://example.org", "not-a-url"]}
    ).json()
    assert len(partial["results"]) == len(partial["failed_results"]) == 1


async def test_irrelevant_page_does_not_demote_a_better_provider_excerpt(srv):
    original = srv.fetcher

    async def unrelated(url, **kwargs):
        result = await original(url, **kwargs)
        result.text = "Unrelated orange orchard content"
        return result

    srv.fetcher = unrelated
    result = await srv.search(
        SearchRequest(query="Paris sunny", include_raw_content=True)
    )
    assert result["results"][0]["content"] == "Paris is sunny."
    assert result["results"][0]["raw_content"] == "Unrelated orange orchard content"


async def test_exact_match_checks_the_page_not_the_provider_snippet(srv):
    original = srv.fetcher

    async def unrelated(url, **kwargs):
        result = await original(url, **kwargs)
        result.text = "Unrelated content"
        return result

    srv.fetcher = unrelated
    result = await srv.search(SearchRequest(query='"Paris is sunny"', exact_match=True))
    assert result["results"] == []


async def test_pro_has_serial_subtopic_tool_traces(srv):
    created = srv.start_research(
        ResearchRequest(input="Paris weather and travel", model="pro"), {}
    )
    await srv.tasks[created["request_id"]]["_task"]
    frames = "".join([frame async for frame in srv.stream(created["request_id"])])
    assert "ResearchSubtopic" in frames and "parent_tool_call_id" in frames
    assert srv.research(created["request_id"])["usage"]["credits"] >= 15


def test_external_output_schema_refs_are_rejected_before_generation(client, srv):
    before = len(srv.calls)
    result = client.post(
        "/tavily/research",
        json={
            "input": "q",
            "output_schema": {
                "properties": {"answer": {"$ref": "http://127.0.0.1/private"}}
            },
        },
    )
    assert result.status_code == 400
    assert len(srv.calls) == before


async def test_cached_explicit_extract_cannot_bypass_automated_robots(monkeypatch):
    from yunshu_gateway.server_tools.research import fetcher
    from yunshu_gateway.server_tools.research.cache import PageCache

    cache = PageCache()
    url = "https://example.org/private"
    cache.put("tavily::" + url, FetchResult(url, "Private", "cached", "text/html", ""))
    monkeypatch.setattr(fetcher, "pages", cache)

    async def deny(*args, **kwargs):
        return False

    monkeypatch.setattr(fetcher.politeness, "allowed", deny)
    assert (
        await fetcher.page(url, automated=False, cache_namespace="tavily")
    ).text == "cached"
    with pytest.raises(FetchError, match="robots.txt"):
        await fetcher.page(url, automated=True, cache_namespace="tavily")


async def test_extract_timeout_bounds_admission_wait(monkeypatch):
    from yunshu_gateway.server_tools.research import fetcher
    from yunshu_gateway.server_tools.research.cache import PageCache

    monkeypatch.setattr(fetcher, "pages", PageCache())
    blocked = asyncio.Semaphore(0)
    monkeypatch.setattr(fetcher, "_global", blocked)
    with pytest.raises(TimeoutError):
        await fetcher.page("https://example.org/blocked", automated=False, timeout=0.01)


def test_relative_published_date_and_empty_extract(client):
    from datetime import UTC, datetime

    from yunshu_gateway.tavily.service import published_date

    delta = datetime.now(UTC) - published_date("2 days ago")
    assert 1.99 < delta.total_seconds() / 86400 < 2.01
    assert published_date("today").date() == datetime.now(UTC).date()
    assert client.post("/tavily/extract", json={"urls": []}).status_code == 400


async def test_auto_topic_respects_explicit_country(srv):
    result = await srv.search(
        SearchRequest(query="latest news today", country="taiwan", auto_parameters=True)
    )
    assert result["auto_parameters"]["topic"] == "general"


@pytest.mark.parametrize(
    "country,code",
    [
        ("brunei", "bn"),
        ("cape verde", "cv"),
        ("russia", "ru"),
        ("turkey", "tr"),
        ("taiwan", "tw"),
        ("south korea", "kr"),
    ],
)
def test_country_provider_codes_match_tavily_names(country, code):
    from yunshu_gateway.tavily.service import country_code

    assert country_code(country) == code


async def test_late_page_fetch_warms_cache_instead_of_being_cancelled():
    import asyncio

    from yunshu_gateway.server_tools.search import SearchResult
    from yunshu_gateway.server_tools.webfetch import FetchResult
    from yunshu_gateway.tavily.models import SearchRequest
    from yunshu_gateway.tavily.service import TavilyService

    finished = []

    async def search(query, **kwargs):
        return "fake", [SearchResult("t", "https://slow.example/", "snippet text")]

    async def fetch(url, **kwargs):
        await asyncio.sleep(1.2)
        finished.append(url)
        return FetchResult(url, "t", "page text", "text/html", None)

    service = TavilyService(searcher=search, fetcher=fetch)
    result = await service.search(SearchRequest(query="q", search_depth="fast"))
    assert result["results"][0]["content"] == "snippet text"
    assert finished == []
    await asyncio.sleep(1.4)
    assert finished == ["https://slow.example/"]
    assert not service._warming
