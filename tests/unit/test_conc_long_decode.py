from __future__ import annotations

import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "conc_long_decode",
    Path(__file__).parents[2] / "scripts/research/conc_long_decode.py",
)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_stream_stats_rate_and_ttft():
    s = m.stream_stats(10.0, [(12.0, 1), (13.0, 1), (14.0, 1)], 5)
    assert s["ttft_s"] == 2.0 and s["decode_tok_s"] == 2.0  # 4 tokens over 2 s


def test_stream_stats_without_chunks():
    assert m.stream_stats(0.0, [], 0)["decode_tok_s"] is None


def test_aggregate_span_and_overlap():
    streams = [
        {"first": 10.0, "last": 20.0, "tokens": 101},
        {"first": 14.0, "last": 24.0, "tokens": 101},
    ]
    agg = m.aggregate(streams)
    assert agg["aggregate_tok_s"] == round(202 / 14.0, 2)
    assert agg["overlap_s"] == 6.0
