"""Delta debugging planner for VF-ORDER1: fake oracles only, no GPU, no cell runs."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify.ddmin import DDMin  # noqa: E402


def _drive(prefix: list[str], culprits: set[str]) -> tuple[DDMin, int]:
    d = DDMin(prefix)
    calls = 0
    while (cand := d.next()) is not None:
        calls += 1
        d.report(culprits <= set(cand))
    return d, calls


def test_single_culprit_c3():
    cells = [f"c{i}" for i in range(8)]
    d, _ = _drive(cells, {"c3"})
    assert d.minimal == ["c3"]


def test_pair_culprit_c2_c7():
    cells = [f"c{i}" for i in range(10)]
    d, _ = _drive(cells, {"c2", "c7"})
    assert d.minimal == ["c2", "c7"]


def test_never_fails_checks_full_prefix_only():
    cells = [f"c{i}" for i in range(6)]
    d = DDMin(cells)
    assert d.next() == cells
    d.report(False)
    assert d.next() is None
    assert d.minimal == []


def test_sixteen_cells_single_culprit_within_nine_calls():
    cells = [f"c{i}" for i in range(16)]
    for i in range(16):
        d, calls = _drive(cells, {f"c{i}"})
        assert d.minimal == [f"c{i}"]
        assert calls <= 9, f"c{i}: {calls} oracle calls"


def test_a_reduction_that_keeps_the_whole_set_raises_instead_of_hanging(monkeypatch):
    from yunshu_verify import ddmin

    monkeypatch.setattr(
        ddmin, "_split", lambda items, n: [list(items)] * n
    )  # every "complement" is a chunk equal to the set
    d = ddmin.DDMin([f"c{i}" for i in range(4)])
    with pytest.raises(RuntimeError, match="no progress"):
        while d.next() is not None:
            d.report(True)
