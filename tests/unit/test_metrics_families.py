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
