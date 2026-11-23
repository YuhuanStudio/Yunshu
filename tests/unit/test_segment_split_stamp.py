"""P-3: the packed layer enters the prefill / tail scope with the segment's own split bit (Segment.split, stamped by the
driver from the load decision); the driver stamps the plan's bit on every prompt segment."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.arch.qwen35 import forward
from yunshu_engine.blocks import span
from yunshu_engine.kernels import gdn_prefill


class _Model:
    def __init__(self):
        self.seen = []

    def __call__(self, ids, cache=None, **kw):
        self.seen.append((span.split_active(), gdn_prefill.in_tail()))
        return mx.zeros((1, int(ids.shape[1]), 4))


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("rows", [3, 100])
def test_lane_forward_runs_in_the_segments_own_split_scope(split, rows):
    lm = SimpleNamespace(model=_Model())
    seg = span.Segment(["c"], mx.arange(rows, dtype=mx.int32), 2048, 1 << 60, 2048)
    seg.split = split
    forward.lane_forward(lm, seg)
    assert lm.model.seen == [(split, rows <= 48)]


def test_the_driver_stamps_the_plan_bit_on_prompt_segments():
    import inspect

    from yunshu_engine.round_driver import driver

    src = inspect.getsource(driver)
    assert "split=self.plan_split" in src
