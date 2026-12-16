"""Auto web search spends paid providers' credits only when the free sources fall short, and stops at the daily cap.

12-17: every query went to every keyed provider in parallel; a measurement run used up the user's Tavily month in two days.
"""

from __future__ import annotations

import asyncio

import pytest

from yunshu_gateway.server_tools import metasearch
from yunshu_gateway.server_tools.search import SearchProvider, SearchResult


class Fake(SearchProvider):
    def __init__(self, name, rows):
        self.name = name
        self.key = name
        self.rows = rows
        self.calls = 0

    async def search(self, query, *, limit, client, **kwargs):
        self.calls += 1
        return [
            SearchResult(
                title=f"{self.name}{i}",
                url=f"https://{self.name}.example/{i}",
                snippet="s",
            )
            for i in range(self.rows)
        ]


@pytest.fixture(autouse=True)
def _clean(monkeypatch, tmp_path):

    monkeypatch.setenv("YUNSHU_WEB_SEARCH_HEALTH_FILE", str(tmp_path / "health.json"))
    metasearch._health.clear()
    yield
    metasearch._health.clear()


def _run(ms):
    return asyncio.run(ms.search("q", limit=5, client=None))


def test_enough_free_rows_never_call_the_paid_provider():
    free, paid = Fake("wikipedia", 4), Fake("tavily", 4)
    rows = _run(metasearch.Metasearch([free, paid]))
    assert free.calls == 1 and paid.calls == 0
    assert len(rows) == 4


def test_too_few_free_rows_ask_the_paid_provider_and_merge():
    free, paid = Fake("wikipedia", 1), Fake("tavily", 4)
    rows = _run(metasearch.Metasearch([free, paid]))
    assert free.calls == 1 and paid.calls == 1
    assert len(rows) == 5


def test_the_paid_provider_stops_at_the_daily_cap(monkeypatch):
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT", "2")
    free, paid = Fake("wikipedia", 0), Fake("tavily", 3)
    ms = metasearch.Metasearch([free, paid])
    for _ in range(4):
        _run(ms)
    assert paid.calls == 2


def test_todays_count_survives_a_restart(monkeypatch):
    monkeypatch.setenv("YUNSHU_WEB_SEARCH_PAID_DAILY_LIMIT", "2")
    free, paid = Fake("wikipedia", 0), Fake("tavily", 3)
    ms = metasearch.Metasearch([free, paid])
    _run(ms)
    _run(ms)
    metasearch._health.clear()  # a new process
    ms2 = metasearch.Metasearch([free, paid])
    _run(ms2)
    assert paid.calls == 2
