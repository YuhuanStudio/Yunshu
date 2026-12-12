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


def test_gap_stats_window_and_percentiles():
    t = [0.0, 0.1, 0.2, 1.2, 1.3, 1.4]
    g = m.gap_stats(t)
    assert g["tokens"] == 6 and g["gap_max_s"] == 1.0 and g["gap_p50_s"] == 0.1
    d = m.gap_stats(t, 0.0, 0.2)
    assert d["tokens"] == 3 and d["gap_max_s"] == 0.1
    assert m.gap_stats(t, 5.0, 6.0) == {"tokens": 0}


def test_contended_gaps_side_windows():
    run = {"first": 0.0, "times": [0.0, 0.1, 0.2, 1.5, 1.6, 1.7]}
    side = {"t_start": 0.25, "first": 1.4, "times": [1.4, 1.5]}
    g = m.contended_gaps([run, side], side=True)[0]
    assert g["before"]["tokens"] == 3
    assert g["during"]["tokens"] == 0
    assert g["after"]["tokens"] == 3
