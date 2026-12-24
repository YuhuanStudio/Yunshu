"""A plain keyed row with a presence / frequency penalty draws its next step ahead (C31): the device counts equal the window arithmetic."""

from types import SimpleNamespace

import mlx.core as mx
import pytest

from yunshu_engine.round_driver import driver
from yunshu_engine.text_logit_processors import GeneratedTokenPenalty


def _logits(vocab=16):
    return (
        (mx.arange(vocab, dtype=mx.float32) / 7.0 - 1.0)
        .astype(mx.bfloat16)
        .reshape(1, vocab)
    )


@pytest.mark.parametrize("fp,pp", [(0.0, 1.5), (0.5, 0.0), (0.7, -2.0)])
@pytest.mark.parametrize("pending,feed", [(3, 5), (5, 5), (0, 15)])
def test_ahead_penalty_equals_the_window_rows_last_row(fp, pp, pending, feed):
    pen = GeneratedTokenPenalty(fp, pp)
    pen.commit_tokens([1, 2, 3, 3])  # a window ran first in the driver; counts exist
    pen._counts(16)
    pen.commit_tokens([1, 2, 3, 3])
    lg = _logits()
    window = mx.array([pending, feed], dtype=mx.int32)
    want = driver.window_penalty(pen, mx.concatenate([lg, lg]), window)[1:2]
    got = driver.ahead_penalty(pen, lg, pending, mx.array([feed], dtype=mx.int32))
    assert got.dtype == want.dtype and bool(mx.array_equal(got, want))


def test_ahead_penalty_changes_no_state():
    pen = GeneratedTokenPenalty(0.0, 1.5)
    pen._counts(16)
    before = pen._cnt
    driver.ahead_penalty(pen, _logits(), 2, mx.array([4], dtype=mx.int32))
    assert (
        bool(mx.array_equal(pen._cnt, before)) and float(pen._cnt.sum().item()) == 0.0
    )


def _row(**kw):
    base = dict(
        ngram=None,
        force=None,
        miro=None,
        penalty=None,
        generic=False,
        drafting=False,
        replay=[],
        failures=0,
        queue_failures=0,
        req=SimpleNamespace(guide=None, processors=[], budget=None, sampling=None),
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _blockers(rows):
    fake = SimpleNamespace(
        rows=rows, dflash=None, head=None, batch=SimpleNamespace(rows=rows)
    )
    return driver.RoundDriver._pipeline_blockers(fake)


def test_plain_keyed_penalty_row_does_not_block_the_pipeline():
    pen = GeneratedTokenPenalty(0.0, 1.5)
    row = _row(
        penalty=pen,
        req=SimpleNamespace(
            guide=None, processors=[pen], budget=None, sampling=object()
        ),
    )
    assert "penalty" not in _blockers([row])


@pytest.mark.parametrize("field", ["generic", "drafting"])
def test_drafting_or_generic_penalty_rows_still_block(field):
    pen = GeneratedTokenPenalty(0.0, 1.5)
    row = _row(
        penalty=pen,
        req=SimpleNamespace(
            guide=None, processors=[pen], budget=None, sampling=object()
        ),
        **{field: True},
    )
    assert "penalty" in _blockers([row])
