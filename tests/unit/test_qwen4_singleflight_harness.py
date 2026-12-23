import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

from qwen4_singleflight import DEFAULT_CELLS, parse_cells, rate, summarize  # noqa: E402


def test_cells_parse():
    assert parse_cells("16k:4:shared,64K:2:cancel") == [
        (16384, 4, "shared"),
        (65536, 2, "cancel"),
    ]
    assert len(parse_cells(DEFAULT_CELLS)) == 18
    with pytest.raises(ValueError):
        parse_cells("16k:4:other")


def test_summary_leaves_out_the_cancelled_request():
    rows = [
        {"cancelled": True},
        {"ttft": 3.0, "prompt_tokens": 100, "cached": 64},
        {"ttft": 1.0, "prompt_tokens": 100, "cached": 0},
    ]
    s = summarize(rows)
    assert (s["requests"], s["prefilled_tokens"], s["cached_tokens"]) == (2, 136, 64)
    assert (s["ttft_min"], s["ttft_mean"], s["ttft_max"]) == (1.0, 2.0, 3.0)


def test_running_row_rate_counts_only_the_window():
    marks = [(1.0, 10), (2.0, 4), (2.5, 6), (9.0, 100)]
    assert rate(marks, 1.0, 3.0) == 5.0
    assert rate(marks, 3.0, 3.0) == 0.0


def test_longest_gap_reads_only_pauses_that_reach_into_the_window():
    from qwen4_singleflight import longest_gap

    marks = [0.0, 5.0, 5.1, 6.0, 20.0]
    assert round(longest_gap(marks, 5.05, 5.9), 3) == 0.9
    assert longest_gap(marks, 5.05, 7.0) == 14.0
    assert longest_gap([], 0.0, 1.0) == 0.0
