"""Draft depth evidence: per-depth window counts and per-position acceptance of a row drafter, and the probe's arm
suffixes (ds90b4 = draft ceiling, ds90p97 = pruning coverage) and row-line parsing."""

import importlib.util
from pathlib import Path

from yunshu_engine.round_driver.ngram import NgramDrafter

_SPEC = importlib.util.spec_from_file_location(
    "bigmoe_serve_probe",
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "research"
    / "bigmoe_serve_probe.py",
)
probe = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(probe)


def test_depth_report_counts_windows_per_depth_and_acceptance_per_position():
    d = NgramDrafter("ngram", proposer=object())
    # depth 3: all land; depth 3: first lands, second misses; depth 2: first misses
    d.observe(3, 3)
    d.observe(3, 1)
    d.observe(2, 0)
    assert d.depth_stats == {3: [2, 4], 2: [1, 0]}
    # position 0 tried in 3 windows, landed in 2; position 1 tried in 2 (the window that missed at 0 never reached it)
    # position 1: window 1 landed, window 2 missed; position 2: only window 1 reached it and it landed
    assert d.pos_stats[0] == [3, 2]
    assert d.pos_stats[1] == [2, 1]
    assert d.pos_stats[2] == [1, 1]
    assert d.depth_report() == "depths 2:1 3:2 pos 0.67 0.50 1.00"


def test_depth_report_without_windows():
    assert NgramDrafter("ngram", proposer=object()).depth_report() == "depths - pos -"


def test_cost_report_lists_step_ms_by_window_length():
    d = NgramDrafter("ngram", proposer=object())
    assert d.cost_report() == "-"
    d.observe_step(1, 0.01)  # the first step after a prompt is not recorded
    d.observe_step(1, 0.028)
    d.observe_step(2, 0.047)
    assert d.cost_report() == "1:28.0 2:47.0"


def test_probe_arm_suffixes():
    assert probe.share_arm("ds90") == 0.90
    assert probe.share_arm("ds90b4p97") == 0.90
    assert probe.share_arm("streamed65") is None
    assert probe.arm_extra_env("ds90") == {}
    assert probe.arm_extra_env("ds90b6") == {"YUNSHU_MTP_BLOCK_SIZE": "6"}
    assert probe.arm_extra_env("ds75p95") == {"YUNSHU_ESTREAM_PRUNE_COVERAGE": "0.95"}
    assert probe.arm_extra_env("ds100a9139") == {
        "YUNSHU_ESTREAM_PRUNE_COVERAGE": "0.9139",
        "YUNSHU_ESTREAM_PRUNE_MODE": "alias",
    }
    assert probe.share_arm("ds100a9139") == 1.0
    assert probe.arm_extra_env("ds90b4p97") == {
        "YUNSHU_MTP_BLOCK_SIZE": "4",
        "YUNSHU_ESTREAM_PRUNE_COVERAGE": "0.97",
    }


def test_row_stats_parses_depth_and_position_acceptance(tmp_path):
    log = tmp_path / "s.log"
    log.write_text(
        "x\nRound driver dspark row: 54 windows, 130 drafted, 110 accepted, 164 tokens (depths 2:30 3:24 pos 0.91 0.85 0.80)\n"
    )
    row, line = probe.row_stats(str(log), 0)
    assert row["windows"] == 54 and row["accepted"] == 110
    assert row["depths"] == {2: 30, 3: 24}
    assert row["pos_accept"] == [0.91, 0.85, 0.80]
    assert "dspark row" in line
