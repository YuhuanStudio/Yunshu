import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))

from qwen4_singleflight import DEFAULT_CELLS, parse_cells, summarize  # noqa: E402


def test_cells_parse():
    assert parse_cells("16k:4:shared,64K:2:cancel") == [
        (16384, 4, "shared"),
        (65536, 2, "cancel"),
    ]
    assert len(parse_cells(DEFAULT_CELLS)) == 9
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
