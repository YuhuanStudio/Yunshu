from __future__ import annotations

from tests.support.harness_path import use_harness

use_harness()
import decisions_probe as dp  # noqa: E402


def test_diff_helpers():
    assert dp.flat([[1.0, 2.0], [3.0]]) == [1.0, 2.0, 3.0]
    assert dp.max_abs_diff([1.0, 2.0], [1.0, 2.5]) == 0.5
    assert dp.max_abs_diff([], []) == 0.0
