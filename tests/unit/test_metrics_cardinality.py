"""MetricsMiddleware is the OUTERMOST middleware (runs before auth), so the
request path is attacker-controlled. _normalize_endpoint passes short unknown paths
through raw, so an unauthenticated attacker looping GET /a, /b, … would grow the
per-endpoint metrics dicts without bound (OOM). Cap the distinct-endpoint count."""

from __future__ import annotations

from yunshu_gateway.middleware.metrics import _MAX_DISTINCT_ENDPOINTS, _Metrics


def test_distinct_endpoint_cardinality_is_bounded():
    m = _Metrics()
    # Simulate an attacker hammering thousands of distinct short paths.
    for i in range(_MAX_DISTINCT_ENDPOINTS * 4):
        m.record_request(
            endpoint=f"/attack-{i}", method="GET", status=404, latency=0.001
        )
    # The per-endpoint dicts must not have grown unbounded — overflow paths collapse
    # into a single bucket once the cap is hit.
    assert len(m.latency_total_count) <= _MAX_DISTINCT_ENDPOINTS + 1
    assert "/{other}" in m.latency_total_count  # overflow bucket exists
    # request series are method, endpoint, status — also bounded (endpoint is capped).
    series = [
        ln
        for ln in m.pm.generate().split("\n")
        if ln.startswith("yunshu_http_requests_total{")
    ]
    assert len(series) <= (_MAX_DISTINCT_ENDPOINTS + 1) * 2  # generous bound


def test_known_endpoints_still_tracked_individually():
    m = _Metrics()
    m.record_request("/v1/chat/completions", "POST", 200, 0.5)
    m.record_request("/v1/chat/completions", "POST", 200, 0.7)
    m.record_request("/v1/models", "GET", 200, 0.01)
    assert m.latency_total_count["/v1/chat/completions"] == 2
    assert m.latency_total_count["/v1/models"] == 1
    assert "/{other}" not in m.latency_total_count  # under the cap, no overflow


def test_internal_reads_only_excluded_for_direct_loopback():
    import asyncio

    from yunshu_gateway.middleware.metrics import MetricsMiddleware

    recorded = []

    async def app(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    middleware = MetricsMiddleware(app)
    middleware._record = lambda *args: recorded.append(args)

    async def run(peer, path, method="GET", extra=()):
        scope = {
            "type": "http",
            "method": method,
            "path": path,
            "client": (peer, 1234),
            "headers": [(b"x-yunshu-internal", b"1"), *extra],
        }

        async def receive():
            return {"type": "http.request", "body": b""}

        async def send(message):
            pass

        await middleware(scope, receive, send)

    asyncio.run(run("127.0.0.1", "/health"))
    asyncio.run(run("127.0.0.1", "/health/live"))
    asyncio.run(run("127.0.0.1", "/health/ready"))
    asyncio.run(run("127.0.0.1", "/v1/yunshu/maintenance"))
    assert not recorded
    asyncio.run(run("192.0.2.1", "/health"))
    asyncio.run(run("127.0.0.1", "/health", extra=[(b"x-forwarded-for", b"192.0.2.1")]))
    asyncio.run(run("127.0.0.1", "/v1/chat/completions", method="POST"))
    assert len(recorded) == 3
