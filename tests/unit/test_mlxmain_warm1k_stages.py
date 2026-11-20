"""CPU test of the warm-TTFT stage probe's parser and summary (no engine, no GPU)."""

import importlib.util
from pathlib import Path

import pytest

_PATH = (
    Path(__file__).resolve().parents[2] / "scripts/research/mlxmain_warm1k_stages.py"
)
_spec = importlib.util.spec_from_file_location("mlxmain_warm1k_stages", _PATH)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)

LINE = (
    "turn stages: ids=1038 hit=1037 | standing=0.0 vocab=0.1 add=4.2 (lookup=3.1 plan=0.2 boundaries=0.1 hash=0.1 "
    "window=0.0) wait_first=11.0 emit=0.1 other=0.3 total=15.7 ms"
)


def test_parse_reads_every_stage_and_ignores_other_lines():
    row = probe.parse_stage_line(LINE)
    assert row["ids"] == 1038 and row["hit"] == 1037
    assert row["add"] == 4.2 and row["wait_first"] == 11.0 and row["total"] == 15.7
    assert probe.parse_stage_line("APC lookup failed") is None


def test_summarize_takes_medians_and_refuses_no_repeats():
    rows = [dict(probe.parse_stage_line(LINE), wall=w) for w in (16.0, 18.0, 17.0)]
    s = probe.summarize(rows)
    assert s["wall"] == {"median": 17.0, "min": 16.0, "max": 18.0}
    assert "ids" not in s
    with pytest.raises(ValueError):
        probe.summarize([])
