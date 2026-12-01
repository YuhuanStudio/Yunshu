"""Shared helpers of test_round_driver_one_forward.py (moved to tests/support so other test modules do not import a test module)."""

from __future__ import annotations

from tests.support.driver_layers import layer_for

PROMPT = [(7 * i + 11) % 500 for i in range(150)]


def _joined(lm, plain_verify):
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    d = RoundDriver(
        lm, layer=layer_for(lm), plain_verify=plain_verify, stop_tokens=set(), chunk=64
    )
    d.add(Request(PROMPT, 8, handle=0))
    steps = 0
    while not d.batch.rows:
        d.step()
        steps += 1
        assert steps < 50
    return d


def _joined_tree(lm):
    """A driver whose rows decode through the DFlash tree-verify batch (the reference ``tree_forward`` bits): a DFlash drafter
    is present and the row does not draft. A draft-less driver serves plain rows on the shared decode step instead."""
    from tests.support.round_driver_dflash_support import _draft
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    d = RoundDriver(
        lm,
        layer=layer_for(lm),
        dflash_drafter=_draft(lm),
        stop_tokens=set(),
        chunk=64,
    )
    d.add(Request(PROMPT, 8, handle=0, draft=False))
    steps = 0
    while not d.batch.rows:
        d.step()
        steps += 1
        assert steps < 50
    return d
