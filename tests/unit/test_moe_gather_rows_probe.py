import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "moe_gather_rows_probe",
    Path(__file__).resolve().parents[2] / "scripts/research/moe_gather_rows_probe.py",
)
probe = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(probe)


def test_experts_are_distinct_within_a_row_and_shared_across_rows():
    picks = probe.pick_experts(8, 8, 16, seed=1)
    assert all(len(set(row)) == 8 for row in picks)
    assert (
        len({e for row in picks for e in row}) < 8 * 8
    )  # 16 experts, 64 picks: rows must overlap
    assert probe.pick_experts(8, 8, 16, seed=1) == picks


def test_the_probe_runs_on_a_tiny_bank():
    import argparse

    args = argparse.Namespace(
        rows=3, experts=16, hidden=128, inter=64, bits=4, group=64, mode="affine"
    )
    assert probe.probe(args) == 0
