"""/v1/yunshu/cache answers a page of entries; the answer does not grow with the APC entry count."""

import asyncio

import pytest

from yunshu_gateway.routers import monitoring
from yunshu_gateway.routers.yunshu import cache as cache_route


class _Apc:
    def __init__(self, n):
        self.n = n

    def console_snapshot(self):
        return {"entries": [{"id": f"e{i}"} for i in range(self.n)], "events": []}


class _Engine:
    def __init__(self, n):
        self._apc_backend = _Apc(n)


@pytest.mark.parametrize("n", [100, 1000, 10000])
def test_the_page_is_bounded_and_count_is_the_total(monkeypatch, n):
    monkeypatch.setattr(monitoring, "_collect_engines", lambda reg: [("m", _Engine(n))])
    out = asyncio.run(cache_route._cache_data(None))
    assert out["count"] == n and len(out["data"]) == min(
        n, cache_route.PAGE_DEFAULT
    )  # old: n
    tail = asyncio.run(cache_route._cache_data(None, 50, n - 10))
    assert [r["id"] for r in tail["data"]] == sorted(f"e{i}" for i in range(n))[
        n - 10 :
    ]
    assert tail["offset"] == n - 10 and tail["limit"] == 50


def test_pages_are_stable_when_the_apc_iteration_order_changes(monkeypatch):
    import random

    class Shuffled(_Apc):
        def console_snapshot(self):
            rows = [{"id": f"e{i}", "tier": "ram"} for i in range(self.n)]
            # dict order of the live caches differs between two requests
            random.shuffle(rows)
            return {"entries": rows, "events": []}

    class Eng:
        def __init__(self):
            self._apc_backend = Shuffled(100)

    monkeypatch.setattr(
        monitoring, "_collect_engines", lambda reg: [("a", Eng()), ("b", Eng())]
    )
    ids = []
    for off in range(0, 200, 25):
        ids += [
            (r["model"], r["id"])
            for r in asyncio.run(cache_route._cache_data(None, 25, off))["data"]
        ]
    assert len(ids) == len(set(ids)) == 200
