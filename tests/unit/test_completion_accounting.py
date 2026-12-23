"""A finished generation reports its cached tokens and finish reason (B-254).

The engine never passed the cached token count on, so the console's cache efficiency and the cached total were 0
whatever the prefix cache did.
"""

from __future__ import annotations

import pytest

pytest.importorskip("mlx.core")

from yunshu_engine import engine_generate, gateway_link, server_metrics


def test_cached_tokens_and_finish_reason_reach_both_sinks(monkeypatch):
    totals = server_metrics.ServerMetrics()
    counted = []

    class Sink:
        def inc_counter(self, name, labels=None, amount=1):
            counted.append((name, labels.get("finish_reason"), amount))

    monkeypatch.setattr(server_metrics, "get_server_metrics", lambda: totals)
    monkeypatch.setattr(gateway_link, "metrics", lambda: Sink())
    engine_generate._record_completion("m", 1000, 20, 768, "stop")
    engine_generate._record_completion("m", 10, 0, 0, None)
    assert totals.total_cached_tokens == 768
    assert counted == [
        ("kv_cached_prompt_tokens", None, 768),
        ("requests_finished", "stop", 1),
        ("requests_finished", "none", 1),
    ]


def test_the_exporter_knows_the_counters():
    from yunshu_gateway.middleware.prometheus_exporter import PrometheusMetrics

    exporter = PrometheusMetrics()
    exporter.inc_counter("kv_cached_prompt_tokens", {"model_id": "m"}, 5)
    exporter.inc_counter(
        "requests_finished", {"model_id": "m", "finish_reason": "stop"}
    )
    text = exporter.generate()
    assert (
        "yunshu_kv_cached_prompt_tokens_total" in text
        and 'finish_reason="stop"' in text
    )


def test_a_failed_reply_is_counted_as_error(monkeypatch):
    totals = server_metrics.ServerMetrics()
    counted = []
    monkeypatch.setattr(server_metrics, "get_server_metrics", lambda: totals)
    monkeypatch.setattr(
        gateway_link,
        "metrics",
        lambda: type(
            "S",
            (),
            {
                "inc_counter": lambda self, n, labels=None, amount=1: counted.append(
                    labels.get("finish_reason")
                )
            },
        )(),
    )
    engine_generate._record_completion("m", 5, 0, 0, "error")
    assert counted == ["error"]
