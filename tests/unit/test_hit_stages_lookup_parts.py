"""The lookup's parts are logged after the turn-stages line, which keeps its fixed shape for the parsers (probe.TURN_STAGES)."""

import logging

from yunshu_engine import hit_stages


def test_lookup_parts_follow_the_stages_line(caplog):
    hit_stages.begin(owner=7)
    hit_stages.add("lookup", 0.15)
    hit_stages.add("exact", 0.12)
    hit_stages.add("probe", 0.01)
    hit_stages.mark("add_end")
    with caplog.at_level(logging.INFO, logger="yunshu_engine.hit_stages"):
        out = hit_stages.finish(100, 50, 0.0, owner=7)
    assert out is not None and out["exact"] == 120.0
    lines = [r.getMessage() for r in caplog.records]
    assert lines[0].startswith("turn stages: ids=100 hit=50 |")
    assert lines[1] == "lookup parts: probe=10.0 exact=120.0 ms"


def test_no_parts_line_when_the_lookup_did_not_run(caplog):
    hit_stages.begin(owner=8)
    hit_stages.mark("add_end")
    with caplog.at_level(logging.INFO, logger="yunshu_engine.hit_stages"):
        hit_stages.finish(10, 0, 0.0, owner=8)
    assert [r.getMessage() for r in caplog.records if "parts" in r.getMessage()] == []
