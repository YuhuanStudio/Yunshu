"""Which steps of a streamed image generation decode an intermediate preview."""

import pytest

from yunshu_engine.image_engine import preview_due


@pytest.mark.parametrize(
    "interval,total,due",
    [
        (0, 4, []),
        (-1, 4, []),
        (1, 4, [1, 2, 3, 4]),
        (2, 4, [2, 4]),
        (3, 6, [3, 6]),
        (3, 4, [3, 4]),
        (10, 4, [4]),
    ],
)
def test_preview_steps(interval, total, due):
    assert [s for s in range(1, total + 1) if preview_due(s, total, interval)] == due
