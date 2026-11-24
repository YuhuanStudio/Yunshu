"""Benchmark CLI: HTTP failures are not completions."""

from __future__ import annotations

import httpx
import pytest
import typer

from yunshu_cli import benchmark


class _Client:
    def __init__(self, *a, **kw):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    async def post(self, url, **kw):
        return httpx.Response(500, json={"error": "boom"})


def test_throughput_http_errors_are_not_completed(monkeypatch):
    monkeypatch.setattr(httpx, "AsyncClient", _Client)
    with pytest.raises(typer.Exit):
        benchmark.bench_throughput(
            url="http://x", model=None, concurrency=2, num_requests=4, max_tokens=8
        )
