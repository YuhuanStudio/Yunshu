"""A probe of ours is not a finished request (B-137, SPEC-141 part 1).

The row's symptom: 15-token probes counted as finished requests, so every latency median, hit rate
and usage figure the console shows was diluted by work no client asked for. Production's own serve
log had 682 rows of 8666 with ``completion_tokens <= 20``, 442 of them without a client at all.

One mark, three readers: ``request_tracker.is_probe`` (an internal HTTP request, or work inside
``not_counted``) keeps the probe out of the totals behind the console and ``/metrics``
(``_record_completion``, ``_count_prefix_cache``), and the serve log writes the mark so anything
computed from its rows can leave it out.
"""

from __future__ import annotations

import pytest

from yunshu_engine import engine_generate, request_tracker, server_metrics
from yunshu_engine.request_tracker import is_probe, not_counted


@pytest.fixture
def metrics(monkeypatch):
    """One fresh ServerMetrics, the one the engine counts into (not the machine's all-time file)."""
    one = server_metrics.ServerMetrics()
    monkeypatch.setattr(server_metrics, "get_server_metrics", lambda: one)
    return one


class _Sink:
    def __init__(self) -> None:
        self.counters: list[tuple[str, float]] = []

    def inc_counter(self, name, labels=None, amount=1):  # noqa: ANN001
        self.counters.append((name, amount))


@pytest.fixture
def sink(monkeypatch):
    """``_record_completion`` imports ``gateway_link`` inside the function, so the module is what turns."""
    from yunshu_engine import gateway_link

    s = _Sink()
    monkeypatch.setattr(gateway_link, "metrics", lambda: s)
    return s


def test_a_probe_generation_is_not_counted(metrics, sink):
    """The row's own sentence: a load's warm-up plus one request is one request everywhere."""
    with not_counted():
        engine_generate._record_completion("m", 215, 15, 0, "stop")
    engine_generate._record_completion("m", 900, 120, 448, "stop")

    assert metrics.total_requests == 1
    assert [n for n, _ in sink.counters] == [
        "kv_cached_prompt_tokens",
        "requests_finished",
    ]


def test_an_internal_http_request_is_not_counted(metrics, sink):
    token = request_tracker.current_request_info.set(
        type("I", (), {"internal": True})()
    )
    try:
        assert is_probe()
        engine_generate._record_completion("m", 12, 3, 0, "stop")
    finally:
        request_tracker.current_request_info.reset(token)
    assert metrics.total_requests == 0


def test_a_clients_request_is_counted(metrics, sink):
    token = request_tracker.current_request_info.set(
        type("I", (), {"internal": False})()
    )
    try:
        engine_generate._record_completion("m", 900, 120, 0, "stop")
    finally:
        request_tracker.current_request_info.reset(token)
    assert metrics.total_requests == 1


def test_the_hit_rate_ignores_a_probe(monkeypatch):
    """A warm-up always misses; counted, it would drag the served hit rate down."""
    from yunshu_engine import gateway_link
    from yunshu_engine.engine import Engine

    seen: list[str] = []
    monkeypatch.setattr(
        gateway_link,
        "metrics",
        lambda: type(
            "M",
            (),
            {"inc_counter": staticmethod(lambda name, labels=None: seen.append(name))},
        )(),
    )
    row = type("R", (), {"model_name": "m"})()
    Engine._count_prefix_cache(row, 448)
    assert seen == ["kv_prefix_cache_hits"]
    seen.clear()
    with not_counted():
        Engine._count_prefix_cache(row, 0)
    assert seen == []


def test_the_mark_does_not_leak_out_of_its_span():
    assert not is_probe()
    with not_counted():
        assert is_probe()
    assert not is_probe()


def test_the_serve_log_row_says_whose_request_it_was(tmp_path):
    """Listed like any request — nothing is hidden — and marked, so a figure can leave it out."""
    from yunshu_gateway import serve_log

    def info(internal: bool):
        return type(
            "I",
            (),
            {
                "request_id": "r",
                "status": 200,
                "abandoned": False,
                "arrived_wall": 1.0,
                "path": "/v1/chat/completions",
                "client": None if internal else "claude-code",
                "internal": internal,
                "stream": False,
                "concurrency_start": 0,
                "ending": "stop",
                "gen": type("G", (), {"model": "m", "stats": None})(),
            },
        )()

    log = serve_log.ServeLog(tmp_path, 1_000_000, 2)
    monkey_stats = {"prompt_tokens": 215, "completion_tokens": 15, "cached_tokens": 0}
    for internal in (True, False):
        original = serve_log.get_log
        serve_log.get_log = lambda _log=log: _log
        try:
            serve_log.record(info(internal), monkey_stats)
        finally:
            serve_log.get_log = original
    rows = [serve_log.history_row(r) for r in log.read()]
    assert [r["internal"] for r in rows] == [True, False]
    assert all(isinstance(r["internal"], bool) for r in rows)
