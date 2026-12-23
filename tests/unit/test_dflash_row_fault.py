"""A drafting row's failing processor ends that row only (B-009, the DFlash tree draws)."""

from __future__ import annotations

import traceback

import pytest

from tests.support.round_driver_dflash_support import (  # noqa: F401
    _draft,
    _no_credit,
    restore_probe_lane_mode,
    target,
)

mx = pytest.importorskip("mlx.core")


class _Boom:
    """A token mask stand-in the tree path applies through ``window_processed``; it raises on its third window."""

    pipelinable = True

    def __init__(self):
        self.calls = 0
        self.tree = False

    def pure_at(self, generated, logits):
        self.calls += 1
        self.tree |= any(
            f.filename.endswith("dflash.py") for f in traceback.extract_stack()
        )
        if self.calls >= 3:
            raise ValueError("bad processor")
        return logits


def _run(lm, processors):
    from tests.support.driver_layers import layer_for
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    driver = RoundDriver(lm, layer=layer_for(lm), dflash_drafter=_draft(lm), chunk=16)
    driver._credit_prefill = _no_credit
    prompts = [list(range(5, 25)), list(range(40, 62))]
    for i, ids in enumerate(prompts):
        driver.add(
            Request(
                ids, 24, handle=i, draft=True, processors=processors if i == 1 else []
            )
        )
    out, faults = [[], []], []
    steps = 0
    while driver.busy():
        for event in driver.step():
            if event.fault is not None:
                faults.append((event.handle, event.fault))
            else:
                out[event.handle].append(event.token)
        faults += list(driver.failed)
        steps += 1
        assert steps < 100
    return out, faults


def test_the_other_drafting_row_is_untouched(target):
    want, none = _run(target, [])
    assert not none
    boom = _Boom()
    got, faults = _run(target, [boom])
    assert boom.tree, (
        "the processor was not reached through the DFlash draw: the check measures nothing"
    )
    assert [h for h, _ in faults] == [1] and "bad processor" in str(faults[0][1])
    assert got[0] == want[0]
