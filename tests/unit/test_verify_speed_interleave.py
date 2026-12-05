"""The interleave speed cell: its window arithmetic (silence of a stream, rate between two instants) and its declaration."""

from __future__ import annotations

from yunshu_verify.executors import speed
from yunshu_verify.spec import load_cells


def test_max_gap_counts_only_silences_that_overlap_the_window():
    stamps = [(0.0, 1), (1.0, 2), (6.0, 3), (7.0, 4), (20.0, 5)]
    # the 1 -> 6 silence covers the window
    assert speed._max_gap(stamps, 2.0, 5.5) == 5.0
    # the window ends inside the 7 -> 20 silence
    assert speed._max_gap(stamps, 6.5, 8.0) == 13.0
    assert speed._max_gap(stamps, 30.0, 40.0) == 0.0  # no stamp pair reaches it
    assert speed._max_gap(stamps, 1.5, 5.5) == 5.0


def test_rate_is_tokens_between_the_stamps_that_bracket_the_window():
    stamps = [(0.0, 0), (1.0, 10), (2.0, 20), (3.0, 30)]
    assert speed._rate(stamps, 1.0, 3.0) == 10.0
    assert speed._rate(stamps, 1.5, 2.5) == 10.0
    # the stream ended before the window did
    assert speed._rate(stamps, 2.0, 9.0) is None
    assert speed._rate(stamps, 2.0, 2.0) is None


def test_the_interleave_cell_is_declared_and_valid():
    cells = {c.id: c for c in load_cells()}
    cell = cells["speed_interleave"]
    assert cell.params["mode"] == "interleave" and cell.timing
    speed.validate(cell)
