"""B-061, B-064, B-109, B-232: a dead end fails its own request, and four one-place counts."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("llguidance")

from yunshu_engine import constrained_spec
from yunshu_engine.constraint_eos import GrammarDeadEndError
from yunshu_engine.exceptions import EngineStoppedError
from yunshu_engine.round_driver.contracts import Item
from yunshu_engine.round_driver.driver import RoundDriver
from yunshu_engine.tool_call_grammar import BODY, ToolCallGuide


class _Guide:
    """A guide whose grammar has no continuation after ``depth`` accepted tokens."""

    words, constrained, fault = 1, True, None

    def __init__(self, depth):
        self.depth, self.at = depth, 0

    def mask(self):
        if self.at >= self.depth:
            raise GrammarDeadEndError("dead")
        return np.full((1,), -1, dtype=np.int32)

    def arms(self, token):
        return False

    def feed(self, token):
        self.at += 1
        return True

    def checkpoint(self):
        return self.at

    def restore(self, at):
        self.at = at


def test_a_dead_end_behind_a_draft_forbids_it_and_at_the_root_fails_the_row():
    deep = _Guide(1)
    masks = constrained_spec.plan_tree(deep, [1, 2, 3], [-1, 0, 1])
    assert masks[1, 0] == 0 and deep.fault is None and deep.at == 0
    root = _Guide(0)
    constrained_spec.plan_tree(root, [1, 2], [-1, 0])
    assert isinstance(root.fault, GrammarDeadEndError)
    chain = constrained_spec.ConstraintGuide.plan(_Guide(1), [2, 3], 3)
    assert chain[1, 0] == 0
    with pytest.raises(GrammarDeadEndError):
        constrained_spec.ConstraintGuide.plan(_Guide(0), [2], 2)
    assert constrained_spec.forced_tokens(_Guide(0), 4) == []


class _Rejects:
    def is_stopped(self):
        return False

    def consume_token(self, token):
        return False

    def get_error(self):
        return "no"


def test_a_forced_call_never_turns_into_free_text():
    guide = ToolCallGuide.__new__(ToolCallGuide)
    guide.grammar = SimpleNamespace(forced=True, eos_ids=(), words=1)
    guide.matcher, guide.consumed, guide.broken, guide._planning = (
        _Rejects(),
        0,
        False,
        0,
    )
    guide.phase = BODY
    assert not guide._consume(5)
    assert isinstance(guide.fault, GrammarDeadEndError)
    # a mask the matcher cannot produce fails the request too
    guide.fault, guide.phase, guide.matcher = None, BODY, object()
    guide.masked = 0
    with pytest.raises(GrammarDeadEndError):
        guide.fill(np.zeros(1, dtype=np.int32))
    combined = constrained_spec.CombinedGuide(SimpleNamespace(words=1), guide)
    guide.fault = GrammarDeadEndError("inner")
    assert combined.fault is guide.fault


def _row(**kw):
    req = SimpleNamespace(
        guide=None,
        processors=kw.pop("processors", []),
        sampling=None,
        logprobs=kw.pop("logprobs", False),
        top_logprobs=0,
        prompt_logprobs=None,
    )
    row = SimpleNamespace(
        req=req,
        generic=False,
        penalty=None,
        keyed=None,
        force=None,
        base=None,
        miro=None,
        key=None,
        context=[1],
        generated=0,
        pending=1,
        ngram=None,
    )
    vars(row).update(kw)
    return row


def _draw(row, logits, ahead=0):
    driver = RoundDriver.__new__(RoundDriver)
    item = Item("d", row, at=0, count=1)
    return driver._draw([item], None, target_logits=logits, ahead=ahead)[0]


def test_min_tokens_counts_the_draws_still_in_flight():
    seen = []

    class Mask:
        def pure_at(self, generated, logits):
            seen.append(generated)
            return logits

    _draw(_row(processors=[Mask()], generic=True, generated=3), mx.zeros((1, 8)), 1)
    assert seen == [4]


def test_a_forced_budget_token_reports_its_own_logprob():
    logits = mx.array([[0.0, 3.0, 1.0, 0.0]])
    _, token, report = _draw(_row(force=[2], logprobs=True), logits)
    assert token.tolist() == [2] and report is not None


def test_remove_forgets_a_row_waiting_to_join():
    driver = RoundDriver.__new__(RoundDriver)
    gone, kept = object(), object()
    rows = [SimpleNamespace(req=SimpleNamespace(handle=h)) for h in (gone, kept)]
    driver.rows = []
    driver._pending_join = list(rows)
    driver._drop_ahead = lambda g: None
    driver._release = lambda g: None
    driver._deferred_apcs, driver.dflash = [], None
    driver.remove(gone)
    assert driver._pending_join == [rows[1]]


def test_a_request_after_close_is_told_to_retry():
    from yunshu_engine.batch_runner import BatchRunner

    runner = BatchRunner(SimpleNamespace(language_model=None), None)
    runner.close()
    emitted = []
    runner._emit = lambda job, item: emitted.append(item)
    runner._submit(SimpleNamespace(cancel_event=None))
    assert len(emitted) == 1 and isinstance(emitted[0], EngineStoppedError)
