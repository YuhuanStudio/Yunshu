"""R-8c.0 spike: can prometheus_client replace the exposition half of gateway PrometheusMetrics?

Runs a fixed call sequence on PrometheusMetrics (arbitrary label sets, set_counter reset, series cap, label
clearing, over-range histogram observations, NaN gauge, label escaping), then renders the same store three ways and
compares the PARSED samples (prometheus_client.parser): ours (generate), a custom Collector over our store through
prometheus_client's generate_latest, and fixed-labelnames native metrics (which cannot take the call sequence).
Prints the line counts that a wrap would remove. Exit 1 when the collector's samples differ from ours.

usage: prom_wrap_spike.py
"""

from __future__ import annotations

import sys


def sequence(pm) -> None:
    for i in range(3):
        pm.inc_counter("request_total", {"method": "POST", "status": "200"})
    pm.inc_counter("request_total", {"method": "GET", "status": '5"0\n0'})
    pm.inc_counter("tokens_generated_total", None, 7)
    pm.set_counter("kv_prefix_cache_hits", 10, {"model_id": "m1"})
    pm.set_counter("kv_prefix_cache_hits", 4, {"model_id": "m1"})  # source reset
    pm.set_counter("kv_prefix_cache_hits", 5, {"model_id": "m1"})
    for i in range(300):  # series cap 256: oldest evicted
        pm.set_gauge("itl_p50_ms", float(i), {"model_id": f"m{i}"})
    pm.set_gauge("itl_p99_ms", float("nan"), {"model_id": "x"})
    pm.set_gauge("itl_p50_ms", float("inf"), {"model_id": "inf"})
    pm.clear_model_labels("m299")
    for v in (0.001, 0.2, 0.7, 99.0):
        pm.observe_histogram("request_duration_seconds", v, {"endpoint": "/v1/chat"})
    pm.observe_histogram("ttft_seconds", 0.03)
    pm.observe_histogram("ttft_seconds", 12.0)


def samples(text: str) -> dict:
    from prometheus_client.parser import text_string_to_metric_families as parse

    out = {}
    for fam in parse(text):
        for s in fam.samples:
            if (
                s.name.endswith("_created")
                or s.name == "yunshu_exporter_uptime_seconds"
            ):
                continue
            out[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return out


def collector_text(pm) -> str:
    from prometheus_client import CollectorRegistry, generate_latest
    from prometheus_client.core import (
        CounterMetricFamily,
        GaugeMetricFamily,
        HistogramMetricFamily,
    )

    class Store:
        def collect(self):
            for c in pm._counters.values():
                fam = CounterMetricFamily(c._name.removesuffix("_total"), c._help)
                for key, v in c._values.items():
                    fam.add_metric([], v) if False else None
                names = sorted({k for key in c._values for k, _ in key})
                fam = CounterMetricFamily(
                    c._name.removesuffix("_total"), c._help, labels=names
                )
                for key, v in c._values.items():
                    d = dict(key)
                    fam.add_metric([d.get(n, "") for n in names], v)
                yield fam
            for g in pm._gauges.values():
                names = sorted({k for key in g._values for k, _ in key})
                fam = GaugeMetricFamily(g._name, g._help, labels=names)
                for key, v in g._values.items():
                    d = dict(key)
                    fam.add_metric([d.get(n, "") for n in names], v)
                yield fam
            for h in pm._histograms.values():
                names = sorted({k for key in h._bucket_counts for k, _ in key})
                fam = HistogramMetricFamily(h._name, h._help, labels=names)
                for key, bc in h._bucket_counts.items():
                    if not h._counts.get(key):
                        continue
                    d = dict(key)
                    buckets = [(str(u), n) for u, n in zip(h._buckets, bc, strict=True)]
                    buckets.append(("+Inf", h._counts[key]))
                    fam.add_metric([d.get(n, "") for n in names], buckets, h._sums[key])
                yield fam

    reg = CollectorRegistry()
    reg.register(Store())
    return generate_latest(reg).decode()


def main() -> int:
    from yunshu_gateway.middleware import prometheus_exporter as pe

    pm = pe.PrometheusMetrics()
    sequence(pm)
    ours = samples(pm.generate())
    theirs = samples(collector_text(pm))
    missing = {k: v for k, v in ours.items() if k not in theirs}
    extra = {k: v for k, v in theirs.items() if k not in ours}
    changed = {
        k: (v, theirs[k])
        for k, v in ours.items()
        if k in theirs and str(v) != str(theirs[k]) and v == v
    }
    print(f"ours {len(ours)} samples, collector {len(theirs)} samples")
    for name, d in (("missing", missing), ("extra", extra), ("changed", changed)):
        print(f"{name}: {len(d)}", list(d.items())[:4])
    # fixed-labelnames native metric: the call sequence above mixes label sets per metric
    from prometheus_client import Counter, CollectorRegistry

    c = Counter("spike_total", "x", ["method"], registry=CollectorRegistry())
    try:
        c.labels(method="POST", status="200")
        native = "accepted"
    except ValueError as exc:
        native = f"ValueError: {exc}"
    print("native labelnames, a second label set:", native)
    import inspect

    src = inspect.getsource(pe)
    lines = src.count("\n")
    fmt = sum(
        inspect.getsource(o).count("\n")
        for o in (pe._fmt_value, pe._format_labels, pe._label_sort_key)
    )
    fmt += sum(
        inspect.getsource(k.format).count("\n")
        for k in (pe._Counter, pe._Gauge, pe._Histogram)
    )
    print(
        f"module {lines} lines; exposition code a collector wrap removes: {fmt} lines; store (caps, offsets, labels) stays"
    )
    return 1 if (missing or extra or changed) else 0


if __name__ == "__main__":
    sys.exit(main())
