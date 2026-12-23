"""MTP rows under a grammar mask on the round driver (packed Qwen3.5 layer): the tokens and the logprob
reports of accepted draft tokens equal the serial masked decode, spec on == spec off (tolerance 0.0).

Re-creates deleted coverage from 251483464^: test_constrained_spec.py::test_accepted_logprobs_match_serial_rows
and test_mtp_lane_keyed_tokens_and_logprobs, which drove the single-request MTP lane under a constraint.
"""

from __future__ import annotations

import numpy as np
import pytest

from tests.support.driver_layers import layer_for
from tests.support.mask_guide import MaskGuide
from tests.support.round_driver_support import (  # noqa: F401,F811
    one_atom_prefill_segments,
    restore_probe_lane_mode,
    tiny,
)

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.batch_runner import RowParams  # noqa: E402
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402

VOCAB = 512
N = 24
PROMPT = [(7 * i + 11) % 500 for i in range(40)]
SAMPLED = RowParams(0.8, 0.95, 0, 0.0, 21, 0.0)


def run(lm, drafter, *, guide=True, draft=True, sampling=None, propose=None):
    """One request, decoded to its end: ``[(token, logprob report)]`` and the driver."""
    d = RoundDriver(lm, layer=layer_for(lm), drafter=drafter, stop_tokens=set())
    if propose is not None:
        d.head.draft = propose
    d.add(
        Request(
            PROMPT,
            N,
            sampling=sampling,
            handle=0,
            logprobs=True,
            top_logprobs=2,
            draft=draft,
            guide=MaskGuide() if guide else None,
        )
    )
    out, steps = [], 0
    while d.busy():
        out.extend((e.token, e.logprob) for e in d.step() if e.token is not None)
        steps += 1
        assert steps < 200
    return out, d


def proposals(ref_tokens, wrong=False):
    """Drafts that are the serial continuation (all accepted), or with the first proposal of every round
    replaced by a different token (all rejected at that position)."""

    def draft(rows, heads, depths, first=None):
        out = []
        for row, depth in zip(rows, depths, strict=True):
            got = list(ref_tokens[row.generated : row.generated + depth])
            if wrong and got:
                got[0] = (got[0] + 1) % 500
            out.append(mx.array(got, dtype=mx.int32))
        return out

    return draft


@pytest.mark.parametrize("sampled", [False, True])
def test_masked_mtp_rows_match_serial_tokens_and_logprobs(tiny, sampled):  # noqa: F811
    lm, head = tiny
    params = SAMPLED if sampled else None
    serial, _ = run(lm, None, draft=False, sampling=params)
    unmasked, _ = run(lm, None, draft=False, sampling=params, guide=False)
    # the mask is engaged: it changes the reported distribution
    assert [lp for _, lp in unmasked] != [lp for _, lp in serial]
    got, d = run(lm, head, sampling=params)  # the checkpoint's MTP head drafts
    assert d.drafted > 0
    assert got == serial


@pytest.mark.parametrize("sampled", [False, True])
@pytest.mark.parametrize("wrong", [False, True])
def test_accepted_draft_logprobs_under_mask_equal_serial(tiny, sampled, wrong):  # noqa: F811
    lm, head = tiny
    params = SAMPLED if sampled else None
    serial, _ = run(lm, None, draft=False, sampling=params)
    ref_tokens = [t for t, _ in serial]
    got, d = run(lm, head, sampling=params, propose=proposals(ref_tokens, wrong))
    assert got == serial
    if not wrong:
        assert (
            d.accepted > 0
        )  # the masked drafts landed and their logprobs were reported from the window


def test_a_broken_mask_on_drafted_rows_is_detected(tiny, monkeypatch):  # noqa: F811
    lm, head = tiny
    serial, _ = run(lm, None, draft=False)
    ref_tokens = [t for t, _ in serial]

    def unmasked_plan(self, drafts, n_pos):
        return np.full((n_pos, self.words), -1, dtype=np.int32)

    monkeypatch.setattr(MaskGuide, "plan", unmasked_plan)
    try:
        got, _ = run(lm, head, propose=proposals(ref_tokens))
    except (
        AssertionError
    ) as exc:  # the guide's own check caught a masked token being emitted
        assert "masked token" in str(exc)
        return
    assert got != serial
