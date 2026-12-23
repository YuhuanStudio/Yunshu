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


def test_latency_benchmark_stops_at_the_first_refused_connection(monkeypatch):
    import httpx
    from typer.testing import CliRunner

    from yunshu_cli import app

    calls = []

    def refuse(*a, **kw):
        calls.append(1)
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "post", refuse)
    r = CliRunner().invoke(
        app, ["--json", "bench", "latency", "-m", "m", "--url", "http://127.0.0.1:9"]
    )
    assert r.exit_code == 1 and len(calls) == 1
    assert "yunshu serve" in r.stdout
