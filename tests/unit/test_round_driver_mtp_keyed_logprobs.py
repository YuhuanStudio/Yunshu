"""Keyed sampling on MTP rows: with a seed, spec on draws the same tokens and reports the same logprob
values as spec off (exact equality, tolerance 0.0), on the packed layer (Qwen3.5 family, ``DecodeBatch``).

The generic layer takes no drafter (the generic adapter refuses one), so MTP rows exist only on the packed layer
with the tiny model. Re-creates deleted coverage 3 (``tests/unit/test_constrained_spec.py::
test_mtp_lane_keyed_tokens_and_logprobs`` at 251483464^) on the round driver.
"""

import pytest

from tests.support.driver_layers import layer_for
from tests.support.round_driver_support import (  # noqa: E402,F401
    _tiny,
    one_atom_prefill_segments,
    restore_probe_lane_mode,
)

mx = pytest.importorskip("mlx.core")

PROMPT = [(11 * i + 3) % 500 for i in range(37)]
N = 20
SEED = 123


@pytest.fixture(scope="module")
def tiny():
    from yunshu_engine.kernels.ragged_attention import tile_ready

    if not mx.metal.is_available() or not tile_ready():
        pytest.skip("needs M5-class tensor ops")
    return _tiny()


def _params():
    from yunshu_engine.batch_runner import RowParams

    return RowParams(temperature=0.8, top_p=0.95, top_k=8, min_p=0.0, seed=SEED)


def _run(lm, drafter, *, oracle=None, wrong=False):
    """One keyed row to completion: ``[(token, logprob value)]`` and the driver (its counters)."""
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    d = RoundDriver(lm, layer=layer_for(lm), drafter=drafter, stop_tokens=set())
    if oracle is not None:
        # drafts from the spec-off continuation; ``wrong`` breaks each window at a position that varies by step
        def draft(rows, heads, depths, first=None):
            out = []
            for row, depth in zip(rows, depths, strict=True):
                got = list(oracle[row.generated : row.generated + depth])
                if wrong and got:
                    j = row.generated % len(got)
                    got[j] = (got[j] + 1) % 500
                out.append(mx.array(got, dtype=mx.int32))
            return out

        d.head.draft = draft
    d.add(Request(PROMPT, N, handle=0, sampling=_params(), logprobs=True))
    events = []
    steps = 0
    while d.busy():
        events.extend(d.step())
        steps += 1
        assert steps < 500
    got = [(e.token, e.logprob["logprob"]) for e in events if e.token is not None]
    return got, d


@pytest.mark.parametrize("drafts", ["head", "oracle", "wrong_oracle"])
def test_keyed_mtp_row_tokens_and_logprobs_equal_spec_off(tiny, drafts):
    lm, drafter = tiny
    off, _ = _run(lm, None)
    assert len(off) == N
    spec_off_tokens = [t for t, _ in off]
    on, d = _run(
        lm,
        drafter,
        oracle=None if drafts == "head" else spec_off_tokens,
        wrong=drafts == "wrong_oracle",
    )
    assert [t for t, _ in on] == spec_off_tokens
    assert [lp for _, lp in on] == [lp for _, lp in off]
    # the MTP drafts engaged on the keyed row (not a silent serial fallback)
    assert d.drafted > 0
    if drafts == "oracle":
        assert d.accepted > 0
