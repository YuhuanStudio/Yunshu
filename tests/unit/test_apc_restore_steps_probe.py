"""The restore-steps probe (scripts/research/apc_restore_steps_probe.py): its gap statistics, and a tiny run of both modes."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

SCRIPT = (
    Path(__file__).resolve().parents[2] / "scripts/research/apc_restore_steps_probe.py"
)


@pytest.fixture(scope="module")
def probe():
    sys.path.insert(0, str(SCRIPT.parent))
    spec = importlib.util.spec_from_file_location("apc_restore_steps_probe", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_gap_of_a_blocked_round_lands_in_the_restore_window(probe):
    stamps = [0.0, 0.01, 0.02, 0.03, 2.03, 2.04, 2.05]  # a 2 s block closes at 2.03
    out = probe.summarize(stamps, t_begin=0.031, t_end=2.03)
    assert out["before"]["max_ms"] == pytest.approx(10.0)
    assert out["during"]["n"] == 1 and out["during"]["max_ms"] == pytest.approx(2000.0)
    assert out["after"]["n"] == 2


def test_percentile_of_nothing_is_zero(probe):
    assert probe.percentile([], 0.99) == 0.0
    assert probe.summarize([], 0, 1)["during"]["n"] == 0


@pytest.mark.parametrize("mode", ["sync", "steps"])
def test_a_tiny_run_is_bit_identical_in_both_modes(probe, tmp_path, mode):
    pytest.importorskip("mlx.core")
    out = tmp_path / "r.jsonl"
    rc = probe.main(
        [
            "--mode",
            mode,
            "--chunks",
            "3",
            "--tail",
            "50",
            "--extra",
            "64",
            "--layers",
            "1",
            "--decode-ms",
            "1",
            "--warmup",
            "3",
            "--cooldown",
            "3",
            "--dir",
            str(tmp_path),
            "--out",
            str(out),
        ]
    )
    rec = json.loads(out.read_text())
    assert rc == 0 and rec["identical"] is True and rec["mode"] == mode
    if mode == "steps":
        assert rec["rounds_in_restore"] > 3


@pytest.fixture(scope="module")
def beside():
    path = SCRIPT.parent / "apc_restore_beside_decode.py"
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location("apc_restore_beside_decode", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_row_gaps_are_cut_at_the_restore_window(beside):
    stamps = [0.0, 0.012, 0.024, 0.036, 1.036, 1.048, 1.06]
    out = beside.gaps(stamps, t_from=0.03, t_to=1.05)
    assert out["n"] == 3 and out["max_ms"] == pytest.approx(1000.0)
    assert out["over_60ms"] == 1 and out["baseline_p50_ms"] == pytest.approx(12.0)


def test_the_engagement_lines_are_counted(beside, tmp_path):
    log = tmp_path / "s.log"
    log.write_text(
        "APC restore ticket: 150000-token checkpoint, 1 row(s) running, restoring one chunk per round\n"
        "APC restore ticket done: 150000 tokens, 12 step(s), 340 ms of steps (longest 41 ms), 28.3 ms per step, 0.50 s since begin\n"
        "APC disk restore (chunked): 9 chunk file(s) opened in 3 ms, padded build 300 ms (longest eval 20 ms)\n"
    )
    out = beside.engagement(str(log))
    assert out["ticket_started"] == 1 and out["chunked_restores"] == 1
    assert out["ticket_done"] == [
        dict(tokens=150000, steps=12, total_ms=340, longest_ms=41)
    ]


def test_the_beside_decode_harness_parses_its_arguments_and_refuses_a_bad_out(beside):
    with pytest.raises(SystemExit, match="jsonl"):
        beside.main(["--arm", "a=/x", "--model", "/m", "--out", "r.json"])
    with pytest.raises(SystemExit):
        beside.main([])
