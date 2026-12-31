"""B-061, B-064, B-109, B-232: a dead end fails its own request, and four one-place counts."""

from __future__ import annotations

import contextlib
import queue
from types import SimpleNamespace

import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("llguidance")

from yunshu_engine import constrained_spec
from yunshu_engine.batch_runner import BatchRunner, RunStats
from yunshu_engine.constraint_eos import GrammarDeadEndError
from yunshu_engine.exceptions import EngineStoppedError
from yunshu_engine.round_driver.contracts import Item
from yunshu_engine.round_driver.driver import RoundDriver
from yunshu_engine.round_driver.recovery import Recovery
from yunshu_engine.text_utils import StopHoldbackBuffer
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
        replay=[],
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
    driver.recovery = Recovery(driver)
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


@pytest.mark.parametrize("tree", [False, True])
def test_the_token_drawn_behind_an_accepted_dead_end_is_not_sent_as_text(tree):
    # H46 F2: every draft up to the dead end was accepted, so the bonus token came from a mask
    # that forbids everything; the request fails on it instead of one step later
    for committed, fails in ((([2, 7]), True), (([9]), False)):
        guide = _Guide(1)
        if tree:
            constrained_spec.plan_tree(guide, [1, 2, 3], [-1, 0, 1])
        else:
            constrained_spec.ConstraintGuide.plan(guide, [2, 3], 3)
        row = SimpleNamespace(
            req=SimpleNamespace(guide=guide, handle="h", max_tokens=2, budget=None),
            pending=1,
            generated=0,
            context=[],
            penalty=None,
            drafting=False,
            prompt_scores=None,
            finished=False,
            replay=[],
            failures=0,
            key_draws=0,
            ahead=None,
            speech_tap=None,
        )
        row.req.prompt_logprobs = None
        driver = RoundDriver.__new__(RoundDriver)
        driver.stop_tokens, driver.head, driver.rows = set(), None, [row]
        driver._emitted, driver.recovery = [], Recovery(driver)
        out: list = []
        driver._emit(row, committed, None, out)
        assert guide.fault is None  # it would fail the tokens in front as well
        assert [e.token for e in out] == committed
        assert [isinstance(e.fault, GrammarDeadEndError) for e in out] == [False] * (
            len(out) - 1
        ) + [fails]
        assert not guide.dead_paths  # a later window starts clean


class _Rejecting(_Guide):
    """A forced call's guide whose ``feed`` rejects the third token and records the fault, as ``ToolCallGuide`` does."""

    def feed(self, token):
        if token == 13:
            self.fault = GrammarDeadEndError("forced tool call rejected")
            return False
        return super().feed(token)


def _dead_end_runner(guide=None):
    """A runner whose next step emits two accepted tokens and then the token drawn behind a dead end."""
    if guide is None:
        guide = _Guide(2)
        constrained_spec.ConstraintGuide.plan(guide, [11, 12], 3)
    req = SimpleNamespace(
        guide=guide, max_tokens=8, budget=None, prompt_logprobs=None, handle=None
    )
    row = SimpleNamespace(
        req=req,
        pending=1,
        generated=0,
        context=[],
        penalty=None,
        drafting=False,
        prompt_scores=None,
        finished=False,
        replay=[],
        failures=0,
        key_draws=0,
        ahead=None,
        speech_tap=None,
    )
    driver = RoundDriver.__new__(RoundDriver)
    driver.stop_tokens, driver.head, driver.rows = set(), None, [row]
    driver._emitted, driver.recovery = [], Recovery(driver)
    r = BatchRunner.__new__(BatchRunner)
    job = SimpleNamespace(
        ids=[1],
        stats=RunStats(),
        start=0.0,
        abandoned=False,
        priority=0,
        stands_since=0.0,
        stood=0.0,
        cancel_event=None,
        processors=[],
        guide=guide,
        driver=None,
        terminal=False,
        out=queue.Queue(),
    )
    req.handle = job

    def step():
        out: list = []
        driver._emit(row, [11, 12, 13], None, out)
        return out

    stub = SimpleNamespace(
        step=step,
        rows=[],
        can_draft=False,
        remove=lambda handle, **kw: None,
        flush_checkpoints=lambda: None,
    )
    r.driver, r._background_driver, r.drafter, r.apc_manager = stub, None, None, None
    r.driver_busy_meter = SimpleNamespace(span=contextlib.nullcontext)
    r._driver_jobs, r._vocab_owner = {id(job): job}, None
    r._fail_rows = r._note_driver_prefill = lambda driver: None
    r._cleanup_step = lambda job, step, fn: True
    r._emit = lambda j, item: j.out.put(item)
    return r, job


@pytest.mark.parametrize("stops", [[], ["ab"]], ids=["no-stop", "stop-on-the-second"])
def test_a_dead_end_fails_the_request_after_the_tokens_in_front_of_it(stops):
    # the streaming and the non-streaming reply both read this queue in order and leave it at a stop string
    r, job = _dead_end_runner()
    r._step_driver(primary=True)
    holdback = StopHoldbackBuffer(stops)
    text, error = "", None
    while not job.out.empty():
        item = job.out.get()
        if isinstance(item, BaseException):
            error = item
            break
        text += holdback.feed({11: "a", 12: "b"}[item[0]])
        if holdback.contains_stop():  # the engine's own check
            break
    if stops:
        assert holdback.contains_stop() and error is None and text == ""
    else:
        assert text == "ab" and isinstance(error, GrammarDeadEndError)
    assert not r._driver_jobs


@pytest.mark.parametrize("combined", [False, True])
def test_a_rejected_forced_call_keeps_the_tokens_in_front_of_it(combined):
    guide = _Rejecting(9)
    if combined:
        guide = constrained_spec.CombinedGuide(_Guide(9), guide)
    r, job = _dead_end_runner(guide)
    r._step_driver(primary=True)
    items = [job.out.get() for _ in range(job.out.qsize())]
    assert [i[0] for i in items[:2]] == [11, 12]
    assert len(items) == 3 and isinstance(items[2], GrammarDeadEndError)
    assert guide.fault is None and not r._driver_jobs
