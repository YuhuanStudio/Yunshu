"""The /metrics families the gateway exposes today: the metrics-store consolidation (MS-120) may move code between
the four metrics files but must not lose a family (an operator's dashboard or alert keys on the name and the type).
The fixture lists ``name type`` of the cumulative store (middleware/metrics.py) and the typed exporter
(prometheus_exporter.py); extending it is fine, removing a line is a decision."""

import re
from pathlib import Path

from yunshu_gateway.middleware import metrics as mw
from yunshu_gateway.middleware.prometheus_exporter import PrometheusMetrics

GOLDEN = Path(__file__).resolve().parents[1] / "fixtures" / "metrics_families.txt"


def families(text: str) -> set[str]:
    return {f"{n} {t}" for n, t in re.findall(r"^# TYPE (\S+) (\S+)", text, re.M)}


def test_no_metric_family_is_lost():
    store = mw._Metrics()
    store.record_request("/x", "GET", 500, 0.1)
    store.record_tokens(1, 2)
    store.record_inference()
    seen = families(store.to_prometheus(None)) | families(
        PrometheusMetrics().generate()
    )
    want = set(GOLDEN.read_text().split("\n")) - {""}
    assert not want - seen, sorted(want - seen)


def test_the_matcher_reads_type_lines():
    assert families("# HELP a x\n# TYPE a counter\na 1\n# TYPE b gauge\n") == {
        "a counter",
        "b gauge",
    }


def test_series_values_are_what_the_requests_recorded():
    """Value level: the one store renders what the old hand-written exposition did for the same requests."""
    store = mw._Metrics()
    store.record_request("/a", "GET", 200, 0.25)
    store.record_request("/a", "GET", 500, 0.75)
    store.record_tokens(10, 5)
    store.record_inference()
    lines = set(store.pm.generate().split("\n"))
    assert {
        'yunshu_http_requests_total{endpoint="/a",method="GET",status="200"} 1',
        'yunshu_http_requests_total{endpoint="/a",method="GET",status="500"} 1',
        "yunshu_errors_total 1",
        "yunshu_inferences_total 1",
        'yunshu_tokens_total{type="prompt"} 10',
        'yunshu_tokens_total{type="completion"} 5',
        'yunshu_request_latency_seconds{endpoint="/a",quantile="0.5"} 0.2500',
        'yunshu_request_latency_seconds{endpoint="/a",quantile="0.99"} 0.7500',
        'yunshu_request_latency_seconds_sum{endpoint="/a"} 1.0000',
        'yunshu_request_latency_seconds_count{endpoint="/a"} 2',
        'yunshu_request_total{endpoint="/a",method="GET",status="500"} 1',
        "yunshu_tokens_generated_total 5",
    } <= lines
    assert any(ln.startswith("yunshu_uptime_seconds ") for ln in lines)
    assert (store.prompt_tokens, store.completion_tokens) == (10, 5)
    assert (store.inference_count, store.error_count) == (1, 1)


def test_a_private_store_does_not_touch_the_process_wide_one():
    before = mw._metrics.prompt_tokens
    mw._Metrics().record_tokens(7, 7)
    assert mw._metrics.prompt_tokens == before
