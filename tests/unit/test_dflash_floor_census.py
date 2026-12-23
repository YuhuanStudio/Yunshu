"""The floor census: the accepted walk, the cut and the pre-registered verdict (CPU)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "dflash_floor_census",
    Path(__file__).resolve().parents[2] / "scripts/research/dflash_floor_census.py",
)
census = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(census)


def test_the_accepted_walk_follows_the_tree_from_the_root() -> None:
    # node 0 and 2 hang off the root, node 1 off node 0
    tokens, parents = [5, 6, 7], [0, 1, 0]
    assert census.accepted_ranks(tokens, parents, [5, 6, 9]) == [0, 1]
    assert census.accepted_ranks(tokens, parents, [7]) == [2]
    assert census.accepted_ranks(tokens, parents, [8]) == []


def test_a_cut_keeps_the_prefix_at_or_above_the_floor_and_at_least_one() -> None:
    assert census.cut([0.9, 0.5, 0.04, 0.03], 0.05) == 2
    assert census.cut([0.01, 0.001], 0.5) == 1


def test_the_verdict_needs_a_step_crossed_and_little_lost() -> None:
    sure = [0.9] * 4 + [0.01] * 11  # 15 nodes: two 8-row steps, one at a 0.05 floor
    good = [{"probs": sure, "ranks": [0, 1]}] * 10
    assert census.summarise(good)["verdict"] == "open"
    lossy = [{"probs": sure, "ranks": [0, 1, 2, 3, 4]}] * 10
    assert census.summarise(lossy)["verdict"] == "refuted"
    flat = [{"probs": [0.9] * 15, "ranks": [0]}] * 10
    assert census.summarise(flat)["verdict"] == "refuted"
