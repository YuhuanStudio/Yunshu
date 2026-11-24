"""Tool audit T7: the origin table evicts idle origins instead of failing every new origin after 2048."""

import pytest

from yunshu_gateway.server_tools.research import politeness as pol
from yunshu_gateway.server_tools.webfetch import FetchError


def test_idle_origins_are_evicted_when_the_table_is_full(monkeypatch):
    monkeypatch.setattr(pol, "MAX_HOSTS", 3)
    p = pol.Politeness(clock=lambda: 100.0)
    for i in range(3):
        p.host(f"https://h{i}.example/x")
    p.host("https://h3.example/x")  # raised "Origin admission table is full" before
    assert len(p.hosts) == 3 and "https://h0.example" not in p.hosts


def test_cooling_and_busy_origins_are_never_evicted(monkeypatch):
    monkeypatch.setattr(pol, "MAX_HOSTS", 2)
    p = pol.Politeness(clock=lambda: 100.0)
    a, b = p.host("https://a.example/"), p.host("https://b.example/")
    a.blocked_until = 500  # cooling down
    b.next_request = 200  # a request was admitted a moment ago
    with pytest.raises(FetchError):
        p.host("https://c.example/")
    assert set(p.hosts) == {"https://a.example", "https://b.example"}
