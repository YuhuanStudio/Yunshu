"""A step whose GPU work fails ends no running answer (B-534) and loses no token (B-533): the rows go on with exactly the tokens
they would have had. The failure is injected at every point of a run, one run for each, and the device state of the rows that
took part is overwritten first."""
# ruff: noqa: F811  (imported fixtures are used as test arguments)

from __future__ import annotations

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm.models.qwen4_exp.language")

from tests.support.driver_layers import layer, layer_for  # noqa: E402
from tests.support.failed_step_support import (  # noqa: E402
    OOM,
    TIMEOUT,
    Breaker,
    drive,
    run_broken,
    spoil,
    sweep,
)
from tests.support.round_driver_dense_support import tiny_dense  # noqa: E402
from tests.support.round_driver_flashnext_dflash_support import (  # noqa: E402,F401
    dflash,
)
from tests.support.round_driver_flashnext_support import (  # noqa: E402,F401
    PROMPTS,
    cpu,
    fresh_replay_store,
    tiny,
)
from tests.support.round_driver_generic_support import (  # noqa: E402
    TinyLM,
    _ForcedGuide,
    _params,
    prompt,
    prompt_kwargs,
)
from yunshu_engine.memory_admission import MemoryBusyError  # noqa: E402
from yunshu_engine.round_driver import recovery  # noqa: E402
from yunshu_engine.round_driver.driver import Request, RoundDriver  # noqa: E402
from yunshu_engine.sampling_processors import (  # noqa: E402
    ConstraintProcessor,
    Fp32LogitsProcessor,
    TokenMaskProcessor,
)
from yunshu_engine.text_logit_processors import GeneratedTokenPenalty  # noqa: E402

KINDS = [
    "generic",
    "generic_ngram",
    "dense",
    "flash_next",
    "flash_next_mtp",
    "flash_next_dflash",
]
N = 9


def _embedded(lm, ids):
    return {"inputs_embeds": lm.model.embed_tokens(mx.array(ids, dtype=mx.int32))[None]}


@pytest.fixture
def make(request):
    """``make(kind)`` -> (new driver, new request) of one tiny model."""

    def build(kind):
        if kind.startswith("generic"):
            ngram = kind == "generic_ngram"
            lm = TinyLM()
            new = lambda: RoundDriver(  # noqa: E731
                lm, layer=layer("generic", lm), stop_tokens=set(), chunk=8
            )
            kw = lambda ids: {
                "prompt_kwargs": prompt_kwargs(lm, ids),
                "draft": False,
                "ngram": ngram,
            }  # noqa: E731
            if ngram:  # something to copy from
                return new, kw, [prompt(6) * 3, prompt(5, salt=3) * 3, prompt(8) * 3]
            return new, kw, [prompt(18), prompt(11, salt=3), prompt(23, salt=5)]
        if kind == "dense":
            model = tiny_dense()
            lm = model.language_model
            new = lambda: RoundDriver(  # noqa: E731
                model, layer=layer("dense", lm), stop_tokens=set(), chunk=8
            )
            return (
                new,
                lambda ids: {"prompt_kwargs": _embedded(lm, ids), "draft": False},
                [prompt(18), prompt(11, salt=3), prompt(23, salt=5)],
            )
        lm, head = request.getfixturevalue("tiny")
        draft = (
            request.getfixturevalue("dflash") if kind == "flash_next_dflash" else None
        )
        host = SimpleNamespace(language_model=lm)
        mtp = head if kind == "flash_next_mtp" else None
        new = lambda: RoundDriver(  # noqa: E731
            host,
            layer=layer_for(host),
            drafter=mtp,
            dflash_drafter=draft,
            plain_verify=mtp is None and draft is None,
            stop_tokens=set(),
            chunk=8,
            max_draft=1,
        )
        return new, lambda ids: {}, PROMPTS

    return build


def _requests(ids, extra, *, n=N, **kw):
    return [
        Request(
            i,
            n + 2 * k,
            handle=k,
            **extra(i),
            **{a: (v() if callable(v) else v) for a, v in kw.items()},
        )
        for k, i in enumerate(ids)
    ]


@pytest.mark.parametrize(
    "text,stride",
    [
        (TIMEOUT, 7),
        (OOM, 11),
        pytest.param(TIMEOUT, 1, marks=pytest.mark.slow),
        pytest.param(OOM, 1, marks=pytest.mark.slow),
    ],
    ids=["timeout", "oom", "timeout-every", "oom-every"],
)
@pytest.mark.parametrize("kind", KINDS)
def test_a_failure_at_any_point_changes_no_token(make, monkeypatch, kind, text, stride):
    new, extra, ids = make(kind)
    probe = sweep(
        new,
        lambda: _requests(ids, extra),
        monkeypatch,
        text,
        stride,
        sizes=[N, N + 2, N + 4],
        join_after={2: 6},  # the third prompt arrives while the others decode
    )
    drafts = kind.endswith(("ngram", "mtp", "dflash"))
    assert (probe.driver.drafted > 0) == drafts


SAMPLED = {
    "keyed": {"sampling": lambda: _params(seed=7)},
    "stateful key": {"sampling": lambda: _params(seed=7), "processors": list},
    "penalty": {"processors": lambda: [GeneratedTokenPenalty(0.7, 0.3)]},
    "min tokens": {
        "processors": lambda: [
            TokenMaskProcessor(eos_ids=list(range(0, 64, 2)), min_tokens=6)
        ]
    },
    "logprobs": {
        "processors": lambda: [Fp32LogitsProcessor()],
        "logprobs": True,
        "top_logprobs": 2,
    },
}


class _Budget:
    """Forces tokens 1, 2 after the 4th one."""

    def __init__(self):
        self.n, self.queue, self.forced = 0, [], None

    def __call__(self, tok):
        self.n += 1
        if self.n == 4:
            self.queue = [1, 2]
        self.forced = self.queue.pop(0) if self.queue else None

    def pop_forced_token_id(self):
        got, self.forced = self.forced, None
        return got


SAMPLED["budget"] = {"budget": _Budget}
# its ``feed`` refuses any token but the next one of its list
SAMPLED["guide"] = {"guide": lambda: _ForcedGuide(list(range(5, 25)))}


@pytest.mark.parametrize("what", sorted(SAMPLED))
@pytest.mark.parametrize("kind", ["generic", "flash_next_mtp"])
def test_sampling_and_processor_states_go_back_with_the_tokens(
    make, monkeypatch, kind, what
):
    new, extra, ids = make(kind)
    kw = SAMPLED[what]
    if what == "stateful key":
        monkeypatch.setattr(
            "yunshu_engine.keyed_sampling.supports", lambda params: False
        )
    sweep(new, lambda: _requests(ids[:2], extra, **kw), monkeypatch, TIMEOUT, 5)


def test_a_constraint_is_not_fed_a_token_twice():
    class Counts:
        fed: list = []

        def advance_token(self, t):
            self.fed.append(t)

        def allowed_mask(self, tokenizer, vocab):
            return mx.ones((vocab,), dtype=mx.bool_)

    p = ConstraintProcessor(Counts(), None)
    row = mx.zeros((1, 8))
    for t in (4, 5, 6):
        p.process_last_token(t, row)
    p.restart([4, 5])  # the step that fed 6 failed: 6 is the pending token again
    p.process_last_token(6, row)
    p.process_last_token(7, row)
    assert Counts.fed == [4, 5, 6, 7]


def test_min_tokens_counts_only_what_went_out():
    p = TokenMaskProcessor(eos_ids=[3], min_tokens=3)
    row = mx.zeros((1, 8))
    p(None, row)
    for t in (4, 5, 6):  # the last two belong to steps that failed
        last = p.process_last_token(t, row)
    assert float(last[0, 3]) == 0
    p.restart([4])
    assert float(p.process_last_token(5, row)[0, 3]) == float("-inf")
    assert float(p.process_last_token(6, row)[0, 3]) == 0


@pytest.mark.parametrize("kind", KINDS)
def test_memory_for_one_row_only_answers_all_of_them(make, monkeypatch, kind):
    """Every step with two decoding rows runs out of memory: they are paused, newest first, and answered one after the other."""
    new, extra, ids = make(kind)
    want, _ = run_broken(new, _requests(ids, extra), monkeypatch, lambda n, d: None)
    (out, failed, finish), breaker = run_broken(
        new,
        _requests(ids, extra),
        monkeypatch,
        lambda n, d: OOM if len(d.batch.rows) > 1 else None,
    )
    assert out == want[0] and not failed and len(finish) == 3
    assert 1 <= breaker.fired <= 2 * recovery.MAX_PAUSES


def test_background_work_waits_first(make, monkeypatch):
    new, extra, ids = make("generic")
    requests = _requests(ids, extra)
    low = SimpleNamespace(priority=-1)
    requests[0].handle = low
    ended = []
    driver = new()

    def fire(n, d):
        return OOM if len(d.batch.rows) == 3 and not d.recovery.paused else None

    with Breaker(driver, fire).installed(monkeypatch) as breaker:
        real = driver._release

        def release(gone):
            ended.extend(r.req.handle for r in gone)
            return real(gone)

        monkeypatch.setattr(driver, "_release", release)
        out: dict = {1: [], 2: []}
        for r in requests:
            driver.add(r)
        while driver.busy():
            paused = [r.req.handle for r in driver.recovery.paused]
            assert paused in ([], [low])
            for e in driver.step():
                if e.handle in (1, 2):
                    out[e.handle].append(e.token)
    assert breaker.fired == 1 and ended[-1] is low
    assert [len(t) for t in out.values()] == [N + 2, N + 4]


def test_a_paused_row_goes_on_as_soon_as_one_leaves(make, monkeypatch):
    new, extra, ids = make("generic")
    beside = []

    def fire(n, d):
        paused = [r.req.handle for r in d.recovery.paused]
        if paused or beside:
            running = {r.req.handle for r in d.batch.rows}
            beside.append(running)
            return None
        return OOM if len(d.batch.rows) == 3 else None

    requests = _requests(ids, extra)
    requests[1].max_tokens = 40  # the first one leaves long before this one
    (out, failed, _), breaker = run_broken(new, requests, monkeypatch, fire)
    assert breaker.fired == 1 and not failed
    assert [len(t) for t in out.values()] == [N, 40, N + 4]
    assert {1, 2} in beside  # the paused one runs beside it again


@pytest.mark.parametrize("kind", ["generic", "flash_next_mtp"])
def test_a_second_failure_while_a_row_starts_again_ends_nobody(make, monkeypatch, kind):
    """Its prompt is prefilled again when it hits: a new prompt would end there, a row that has answered already does not."""
    new, extra, ids = make(kind)
    want, _ = run_broken(new, _requests(ids, extra), monkeypatch, lambda n, d: None)
    hits = []

    def fire(n, d):
        if not hits:
            if min((r.generated for r in d.batch.rows), default=0) >= 3:
                hits.append("decode")
                return TIMEOUT
        elif len(hits) == 1 and d._prefill_open:
            assert any(r.generated for r in d._prefill_rows)
            hits.append("prefill")
            return TIMEOUT
        return None

    got, _ = run_broken(new, _requests(ids, extra), monkeypatch, fire)
    assert hits == ["decode", "prefill"] and got == want


@pytest.mark.parametrize("text", [TIMEOUT, OOM], ids=["timeout", "oom"])
@pytest.mark.parametrize("kind", ["generic", "flash_next_mtp"])
def test_a_row_that_always_fails_ends_alone(make, monkeypatch, kind, text):
    """No endless retry, and the innocent rows beside it are answered in full."""
    new, extra, ids = make(kind)
    want, _ = run_broken(new, _requests(ids, extra), monkeypatch, lambda n, d: None)

    def fire(n, d):
        bad = any(r.req.handle == 1 and r.generated >= 3 for r in d.batch.rows)
        return text if bad else None

    (out, failed, finish), breaker = run_broken(
        new, _requests(ids, extra), monkeypatch, fire
    )
    assert set(failed) == {1} and str(failed[1]) == text
    assert out[1] == want[0][1][: len(out[1])] and len(out[1]) >= 3
    assert out[0] == want[0][0] and out[2] == want[0][2]
    assert breaker.fired <= 8


def test_a_device_that_is_gone_ends_every_row(make, monkeypatch):
    new, extra, ids = make("generic")
    (out, failed, _), breaker = run_broken(
        new,
        _requests(ids, extra),
        monkeypatch,
        lambda n, d: TIMEOUT if d.batch.rows else None,
    )
    assert set(failed) == {0, 1, 2} and breaker.fired <= 9
    assert all(len(t) <= 1 for t in out.values())


def test_the_last_token_goes_out_although_the_next_step_cannot_be_queued(
    make, monkeypatch
):
    """B-533: the stop token was drawn, the step behind it failed, and a complete answer ended as an error."""
    new, extra, ids = make("generic")
    ((out, _, _), _) = run_broken(
        new, _requests(ids[:1], extra), monkeypatch, lambda n, d: None
    )
    whole = [t for t, _ in out[0]]
    stop = next(t for i, t in enumerate(whole) if i >= 3 and t not in whole[:i])
    driver = new()
    driver.stop_tokens = {stop}
    real = driver._queue_ahead

    def queue(rows, draws):
        if rows[0].generated >= whole.index(stop):
            raise RuntimeError(TIMEOUT)  # as long as it is asked
        return real(rows, draws)

    monkeypatch.setattr(driver, "_queue_ahead", queue)
    out, failed, finish = drive(driver, _requests(ids[:1], extra))
    assert not failed and finish == {0: "stop"}
    assert [t for t, _ in out[0]] == whole[: whole.index(stop) + 1]


def test_an_error_of_the_code_still_ends_the_step(make, monkeypatch):
    new, extra, ids = make("generic")
    driver = new()
    for r in _requests(ids[:1], extra):
        driver.add(r)
    while not driver.batch.rows:
        driver.step()
    monkeypatch.setattr(
        driver.batch, "forward", lambda *a: (_ for _ in ()).throw(ValueError("a bug"))
    )
    with pytest.raises(ValueError, match="a bug"):
        while True:
            driver.step()


def test_a_paused_row_can_be_cancelled_and_does_not_wait_for_ever(make, monkeypatch):
    new, extra, ids = make("generic")
    driver = new()
    fired = []

    def fire(n, d):
        if len(d.batch.rows) == 3 and not fired:
            fired.append(1)
            return OOM

    with Breaker(driver, fire).installed(monkeypatch):
        for r in _requests(ids, extra, n=40):
            driver.add(r)
        while not driver.recovery.paused:
            driver.step()
        (row,) = driver.recovery.paused
        assert row.req.handle == 2
        driver.remove(2)
        assert not driver.recovery.paused and len(driver.rows) == 2
        driver.recovery._pause(driver.rows[-1], "short")
        driver.recovery.paused[0].waiting_since -= recovery.PAUSED_MAX_S + 1
        driver.step()
    ((handle, exc),) = driver.failed
    assert handle == 1 and exc.retry_after_s > 0 and len(driver.rows) == 1


def test_a_speech_row_is_not_run_twice(make, monkeypatch):
    """Its speech model has read the prompt's rows; the row beside it goes on."""
    new, extra, ids = make("generic")
    driver = new()
    for r in _requests(ids[:2], extra):
        driver.add(r)
    while len(driver.batch.rows) < 2:
        driver.step()
    driver.rows[0].speech_tap = object()
    exc = RuntimeError(TIMEOUT)
    driver.failed = []
    assert driver.recovery.recover(exc, []) == []
    assert driver.failed == [(0, exc)] and [r.req.handle for r in driver.rows] == [1]


def test_a_speech_row_is_not_run_twice_when_a_background_row_makes_room(make):
    new, extra, ids = make("generic")
    driver = new()
    for r in _requests(ids[:2], extra):
        driver.add(r)
    while len(driver.batch.rows) < 2:
        driver.step()
    driver.rows[0].speech_tap = object()
    driver.relief = lambda oom, again: True
    exc = RuntimeError(OOM)
    driver.failed = []
    driver.recovery.recover(exc, [])
    assert driver.failed == [(0, exc)] and [r.req.handle for r in driver.rows] == [1]


@pytest.mark.parametrize("where", ["step", "beside"])
def test_a_failed_command_reaches_the_other_driver(make, monkeypatch, where):
    """Two drivers of one model queue their work on one stream: what one loses, the other may have lost too."""
    new, extra, ids = make("generic")
    want, _ = run_broken(new, _requests(ids[:2], extra), monkeypatch, lambda n, d: None)
    one, two = new(), new()
    one.others = two.others = lambda: [one, two]
    out: dict = {0: [], 1: []}
    for driver, request in zip((one, two), _requests(ids[:2], extra), strict=True):
        driver.add(request)

    def step(driver):
        for e in driver.step():
            out[e.handle].append((e.token, None))

    while not all(d.rows and d.rows[0].generated > 2 for d in (one, two)):
        step(one)
        step(two)
    assert two.rows[0].ahead is not None  # its next step is queued
    spoil(two)
    if where == "step":
        spoil(one)
        one.recovery.recover(RuntimeError(TIMEOUT), [])
    else:
        one.recovery.saw(RuntimeError(TIMEOUT))
    assert two.recovery.late is not None
    started, restart = [], two.recovery._restart
    two.recovery._restart = lambda row: (started.append(1), restart(row))
    for _ in range(200):
        step(two)
        step(one)
    assert not one.busy() and not two.busy() and out == want[0]
    assert len(started) == 1  # told once: the two do not go on telling each other


def test_a_next_step_that_is_always_refused_does_not_end_the_answer(make, monkeypatch):
    """It is queued no more behind that row (H109 V4)."""
    new, extra, ids = make("generic")
    want, _ = run_broken(
        new, _requests(ids[:1], extra, n=40), monkeypatch, lambda n, d: None
    )
    driver, refused = new(), []

    def queue(rows, draws):
        refused.append(1)
        raise RuntimeError(OOM)

    monkeypatch.setattr(driver, "_queue_ahead", queue)
    assert drive(driver, _requests(ids[:1], extra, n=40)) == want
    assert len(refused) == 2


def test_no_token_of_a_lost_step_goes_out_when_a_request_arrives(make, monkeypatch):
    """The failure is known between two steps, and a new request is admitted before the next one: that step would first read
    the queued tokens to let it in (H110)."""
    new, extra, ids = make("generic")
    want, _ = run_broken(new, _requests(ids, extra), monkeypatch, lambda n, d: None)
    driver, out = new(), {0: [], 1: [], 2: []}
    requests = _requests(ids, extra)
    for r in requests[:2]:
        driver.add(r)

    def step():
        for e in driver.step():
            out[e.handle].append((e.token, None))

    while len(driver.batch.rows) < 2 or driver.batch.rows[0].ahead is None:
        step()
    driver.recovery.saw(RuntimeError(TIMEOUT))
    spoil(driver)
    driver.add(requests[2])
    while driver.busy():
        step()
    assert out == want[0]


def test_a_copy_for_the_cache_that_always_fails_does_not_end_the_answer(
    make, monkeypatch
):
    """Every restart stores its checkpoints again: after a few it stores none."""
    new, extra, ids = make("generic")
    ids = [list(ids[0]) * 4]
    want, _ = run_broken(
        new, _requests(ids, extra, n=40), monkeypatch, lambda n, d: None
    )
    driver, flushed = new(), []
    driver._apc_manager = driver.apc = _manager()

    def flush(pending):
        if pending:
            flushed.append(1)
            driver.recovery.saw(RuntimeError(TIMEOUT))

    monkeypatch.setattr(driver, "_flush_pending", flush)
    assert drive(driver, _requests(ids, extra, n=40)) == want
    assert 1 < len(flushed) <= recovery.MAX_PAUSES + 1


def test_an_error_behind_the_last_token_is_not_the_next_requests(make, monkeypatch):
    """The answer ended with the token that was drawn: the error of the step queued behind it goes with it (W1)."""
    new, extra, ids = make("generic")
    want, _ = run_broken(new, _requests(ids[:2], extra), monkeypatch, lambda n, d: None)
    tokens = [t for t, _ in want[0][0]]
    last = max(k for k, t in enumerate(tokens) if t not in tokens[:k])
    driver, raised = new(), []
    real = driver._queue_ahead

    def queue(rows, draws):
        if rows[0].req.handle == 0 and rows[0].generated == last:
            raised.append(1)
            raise ValueError("a bug")
        real(rows, draws)

    monkeypatch.setattr(driver, "_queue_ahead", queue)
    first, second = _requests(ids[:2], extra)
    driver.stop_tokens = {tokens[last]}
    out = drive(driver, [first])[0][0]
    assert raised and [t for t, _ in out] == tokens[: last + 1]
    assert driver.recovery.late is None
    driver.stop_tokens = set()
    assert drive(driver, [second])[0][1] == want[0][1]


def test_a_failure_while_nothing_runs_is_not_kept(make):
    import weakref

    new, extra, ids = make("generic")
    driver, other = new(), new()
    driver.others = lambda: [driver, other]

    class Cache:
        pass

    def store():
        cache = Cache()
        held.append(weakref.ref(cache))
        raise RuntimeError(TIMEOUT)

    held: list = []
    try:
        store()
    except RuntimeError as exc:
        driver.recovery.saw(exc)
    assert held[0]() is None
    assert driver.recovery.late is None and other.recovery.late is None


def test_ordinary_failures_keep_the_prefix_cache(make, monkeypatch):
    """Only failed copies switch it off for the rest of a reply (W3); another driver's failures count for nothing (W4)."""
    new, extra, ids = make("generic")
    driver, planned = new(), []
    monkeypatch.setattr(driver, "_plan_only", planned.append)
    driver.add(_requests(ids[:1], extra, n=60)[0])
    while not driver.batch.rows:
        driver.step()
    row = driver.batch.rows[0]
    restored: list = []
    monkeypatch.setattr(driver, "_restore", restored.append)
    planned.clear()
    for _ in range(recovery.MAX_PAUSES + 2):
        row.failures, driver._prefill_rows = 0, [row]
        driver.recovery.recover(RuntimeError(TIMEOUT), [])
    assert len(restored) == recovery.MAX_PAUSES + 2 and not planned
    before = row.restarts
    for _ in range(recovery.MAX_RESTARTS + 2):
        exc = RuntimeError(TIMEOUT)
        driver._prefill_rows = [row]
        driver.recovery.hear(exc)
        driver.recovery.recover(exc, [])
    assert row.restarts == before and driver.rows == [row]


def test_a_cancel_behind_a_known_failure_stores_nothing(make):
    new, extra, ids = make("generic")
    driver, flushed = new(), []
    driver.add(_requests(ids[:1], extra, n=60)[0])
    while not driver.batch.rows:
        driver.step()
    row = driver.batch.rows[0]
    row.apc = SimpleNamespace(
        flush_deferred_checkpoints=lambda: flushed.append(1),
        discard_deferred_checkpoints=lambda: None,
    )
    driver._deferred_apcs = [row.apc]
    driver.recovery.saw(RuntimeError(TIMEOUT))
    driver.remove(0)
    assert not flushed and not driver.rows and driver.recovery.late is None


def test_a_failed_flush_does_not_leave_the_others_unflushed(make):
    new, extra, ids = make("generic")
    driver, flushed = new(), []
    driver.add(_requests(ids[:1], extra)[0])

    def bad():
        raise RuntimeError(TIMEOUT)

    good = SimpleNamespace(flush_deferred_checkpoints=lambda: flushed.append(1))
    driver._flush_pending([SimpleNamespace(flush_deferred_checkpoints=bad), good])
    assert flushed == [1] and driver.recovery.late is not None


def test_an_adopted_tip_that_cannot_be_put_back_reaches_the_rows(make, monkeypatch):
    new, extra, ids = make("generic")
    driver = new()
    for r in _requests(ids[:2], extra, n=60):
        driver.add(r)
    while len(driver.batch.rows) < 2:
        driver.step()

    def bad(row, caches):
        raise RuntimeError(TIMEOUT)

    monkeypatch.setattr(driver, "_republish_reference", bad)
    row = driver.batch.rows[0]
    row.adopted_point = (8, [], [], [], "end")
    driver.remove(row.req.handle)  # cancelled: its tip goes back
    assert driver.recovery.late is not None


def test_a_paused_row_can_move_to_another_driver(make, monkeypatch):
    new, extra, ids = make("generic")
    want, _ = run_broken(new, _requests(ids, extra), monkeypatch, lambda n, d: None)
    one, two, out = new(), new(), {0: [], 1: [], 2: []}
    with Breaker(one, _once(lambda d: len(d.batch.rows) == 3, OOM)).installed(
        monkeypatch
    ):
        for r in _requests(ids, extra):
            one.add(r)
        while not one.recovery.paused:
            for e in one.step():
                out[e.handle].append((e.token, None))
    (row,) = one.recovery.paused
    handle = row.req.handle
    assert one.recovery.move(handle, two.recovery) and not one.recovery.paused
    assert not one.recovery.move(handle, two.recovery)
    two.recovery.room = 1
    while one.busy() or two.busy():
        for e in [*one.step(), *two.step()]:
            out[e.handle].append((e.token, None))
    assert out == want[0]


def test_an_error_of_the_code_while_queueing_costs_no_drawn_token(make, monkeypatch):
    new, extra, ids = make("generic")
    want, _ = run_broken(new, _requests(ids[:1], extra), monkeypatch, lambda n, d: None)
    tokens = [t for t, _ in want[0][0]]
    for stop in (None, tokens[3]):
        driver, out = new(), []
        if stop is not None:
            driver.stop_tokens = {stop}
        real = driver._queue_ahead

        def queue(rows, draws, real=real):
            if rows[0].generated == 3:
                raise ValueError("a bug")
            real(rows, draws)

        monkeypatch.setattr(driver, "_queue_ahead", queue)
        driver.add(_requests(ids[:1], extra)[0])
        try:
            while driver.busy():
                out += [e.token for e in driver.step()]
        except ValueError:
            assert out == tokens[:4] and stop not in tokens[:4]
        else:
            assert stop is not None and out == tokens[: tokens.index(stop) + 1]


def test_every_client_of_a_server_gets_its_whole_reply():
    """Through ``BatchRunner``: memory runs out twice while three replies run. Nobody sees an error, and the prefix cache, from
    which the rows start again, is emptied for the second one only."""
    from tests.support.driver_runner import driver_runner

    model = tiny_dense()

    def answers(times):
        runner = driver_runner(model)
        emptied: list = []
        runner.apc_manager = SimpleNamespace(
            shed_ram=lambda want: emptied.append(len(fired)) or 0
        )
        runner._apc_admit = lambda ids: False
        real, fired = runner.driver.batch.forward, []

        def forward(*a):
            rows = runner.driver.batch.rows
            if len(fired) < times and len(rows) > 1 and rows[0].generated >= 2:
                fired.append(1)
                raise RuntimeError(OOM)
            return real(*a)

        runner.driver.batch.forward = forward
        runner._schedule = lambda: None
        jobs = [
            runner._new_job(ids, max_tokens=12)
            for ids in (prompt(18), prompt(11, salt=3), prompt(23, salt=5))
        ]
        runner._pending.extend(jobs)
        for _ in range(400):
            if all(j.terminal for j in jobs):
                break
            runner._drive_slice_body(False)
        got = []
        for j in jobs:
            items = [j.out.get_nowait() for _ in range(j.out.qsize())]
            got.append([i[0] if isinstance(i, tuple) else i for i in items])
        return got, emptied, len(fired)

    want, _, _ = answers(0)
    got, emptied, fired = answers(2)
    assert [len(t) for t in want] == [13] * 3  # and the mark of the end
    assert got == want and fired == 2
    assert emptied == [2]


# ── the edges (review H102) ────────────────────────────────────────────────────────────────


def _once(cond, text=TIMEOUT):
    hit: list = []

    def fire(n, d):
        if not hit and cond(d):
            hit.append(1)
            return text
        return None

    return fire


def _late(k):
    return lambda d: d.batch.rows and min(r.generated for r in d.batch.rows) >= k


@pytest.fixture
def clock(monkeypatch):
    """The recovery's clock: a sleep moves it."""
    now = [1000.0]
    # the module's own name for it: other threads of the process go on sleeping
    monkeypatch.setattr(
        recovery,
        "time",
        SimpleNamespace(
            monotonic=lambda: now[0],
            sleep=lambda s: now.__setitem__(0, now[0] + 50 * s),
        ),
    )
    return now


@pytest.mark.parametrize("refusals", [2, 10**9])
def test_an_answer_that_reads_its_prompt_again_waits_for_memory(
    make, monkeypatch, clock, refusals
):
    """The gate for the next part of a prompt says no: a prompt without a token ends, a running answer waits (F2)."""
    new, extra, ids = make("generic")
    long = [list(ids[0]) * 4]
    want, _ = run_broken(new, _requests(long, extra), monkeypatch, lambda n, d: None)
    asked: list = []

    def build():
        d = new()
        d.idle_budget = 8

        def gate(row, n):
            if not row.generated:
                return None
            asked.append(clock[0])
            return MemoryBusyError("short", 5) if len(asked) <= refusals else None

        d.chunk_gate = gate
        return d

    (out, failed, _), _ = run_broken(
        build, _requests(long, extra), monkeypatch, _once(_late(3))
    )
    if refusals == 2:
        assert out == want[0] and not failed
    else:
        assert isinstance(failed[0], MemoryBusyError) and out[0] == want[0][0][:3]
        assert 5 <= len(asked) < 10  # it asked less and less often
        assert clock[0] - asked[0] >= recovery.PAUSED_MAX_S


@pytest.mark.parametrize(
    "where", ["relief", "_clear", "_new_cache", "admit", "_restart"]
)
@pytest.mark.parametrize("text", [TIMEOUT, OOM], ids=["timeout", "oom"])
def test_a_failure_in_the_recovery_is_the_next_failed_step(
    make, monkeypatch, where, text
):
    new, extra, ids = make("generic")
    want, _ = run_broken(new, _requests(ids, extra), monkeypatch, lambda n, d: None)
    hit: list = []

    def build():
        d = new()
        inside: list = []
        real = d.recovery._recover

        def recover(*a):
            inside.append(1)
            try:
                return real(*a)
            finally:
                inside.clear()

        d.recovery._recover = recover
        d.relief = lambda oom, again: False
        owner = {
            "relief": d,
            "_new_cache": d,
            "admit": d.layer,
        }.get(where, d.recovery)
        step = getattr(owner, where)

        def bad(*a, **k):
            if inside and not hit:
                hit.append(1)
                if where == "_restart":
                    step(*a, **k)  # half way in
                raise RuntimeError(text)
            return step(*a, **k)

        monkeypatch.setattr(owner, where, bad, raising=False)
        return d

    got, _ = run_broken(
        build, _requests(ids, extra), monkeypatch, _once(_late(3), text)
    )
    assert hit and got == want


def test_a_row_that_was_half_restarted_starts_again(make, monkeypatch):
    """The key of its seed fails, before its processors are set back."""
    monkeypatch.setattr("yunshu_engine.keyed_sampling.supports", lambda params: False)
    new, extra, ids = make("generic")
    kw = {
        "sampling": lambda: _params(seed=7),
        "processors": lambda: [
            TokenMaskProcessor(eos_ids=list(range(0, 64, 2)), min_tokens=6)
        ],
    }
    new_requests = lambda: _requests(ids[:2], extra, **kw)  # noqa: E731
    want, _ = run_broken(new, new_requests(), monkeypatch, lambda n, d: None)
    real, hit = recovery.Recovery._key_after, []

    def key_after(seed, draws):
        if not hit:
            hit.append(1)
            raise RuntimeError(TIMEOUT)
        return real(seed, draws)

    monkeypatch.setattr(recovery.Recovery, "_key_after", staticmethod(key_after))
    got, _ = run_broken(new, new_requests(), monkeypatch, _once(_late(3)))
    assert hit and got == want


def test_a_recovery_that_always_fails_comes_to_an_end(make, monkeypatch):
    new, extra, ids = make("generic")
    driver = new()
    for r in _requests(ids, extra):
        driver.add(r)
    while not driver.batch.rows:
        driver.step()

    def relief(oom, again):
        raise RuntimeError(TIMEOUT)

    driver.relief = relief
    driver.failed = []
    with pytest.raises(RuntimeError, match="GPU Timeout"):
        driver.recovery.recover(RuntimeError(TIMEOUT), [])


def test_every_row_that_leaves_makes_room_for_one(make, monkeypatch, clock):
    """Memory for three rows of five. Two leave in one step: both paused rows go on, one behind the other (F5)."""
    new, extra, ids = make("generic")
    ids = [*ids, ids[0][:9], ids[1][:7]]
    requests = _requests(ids, extra)
    for r, n in zip(requests, (120, 12, 12, 120, 120), strict=True):
        r.max_tokens = n
    driver, waited = new(), 0
    out: dict = {r.handle: [] for r in requests}
    fire = lambda n, d: OOM if len(d.batch.rows) > 3 else None  # noqa: E731
    with Breaker(driver, fire).installed(monkeypatch) as breaker:
        for r in requests:
            driver.add(r)
        while driver.busy():
            for e in driver.step():
                out[e.handle].append(e.token)
            assert not driver.failed
            waited += bool(driver.recovery.paused and len(driver.rows) < 3)
            again = [r for r in driver.rows if r.pauses and r.waiting_since]
            assert len(again) <= 1  # the next one when this one has sent a token
    assert [len(t) for t in out.values()] == [120, 12, 12, 120, 120]
    assert breaker.fired == 2 and waited < 20


def test_a_paused_row_goes_on_when_the_host_has_room_again(make, monkeypatch, clock):
    """Nobody leaves, but another program gave memory back."""
    new, extra, ids = make("generic")
    driver, free = new(), []
    driver.room_for = lambda row: bool(free)
    fire = _once(lambda d: len(d.batch.rows) == 3, OOM)
    with Breaker(driver, fire).installed(monkeypatch):
        for r in _requests(ids, extra, n=60):
            driver.add(r)
        while not driver.recovery.paused:
            driver.step()
        for _ in range(5):
            clock[0] += 10
            driver.step()
        assert driver.recovery.paused
        free.append(1)
        driver.step()
    assert not driver.recovery.paused and len(driver.rows) == 3


def test_a_cancelled_paused_row_wakes_nobody(make, monkeypatch):
    new, extra, ids = make("generic")
    driver = new()
    fire = lambda n, d: OOM if len(d.batch.rows) > 1 else None  # noqa: E731
    with Breaker(driver, fire).installed(monkeypatch):
        for r in _requests(ids, extra, n=40):
            driver.add(r)
        while len(driver.recovery.paused) < 2:
            driver.step()
        driver.remove(driver.recovery.paused[0].req.handle)
        driver.step()
    assert len(driver.recovery.paused) == 1


@pytest.mark.parametrize("kind", ["generic", "flash_next_mtp"])
def test_a_forced_token_takes_no_draw_of_the_seed(make, monkeypatch, kind):
    """A seed whose sampler keeps one key: it goes back by the draws that are out, not by the tokens (F6)."""
    monkeypatch.setattr("yunshu_engine.keyed_sampling.supports", lambda params: False)
    new, extra, ids = make(kind)
    kw = {
        "sampling": lambda: _params(seed=7),
        "processors": list,
        "budget": _Budget,
        "n": 14,
    }
    sweep(new, lambda: _requests(ids[:2], extra, **kw), monkeypatch, TIMEOUT, 5)


@pytest.mark.parametrize("text,again", [(TIMEOUT, True), (OOM, False)])
def test_a_failed_copy_for_the_cache_reaches_the_rows(make, monkeypatch, text, again):
    """A command that failed may have taken queued work of the rows with it; a refused allocation touched nothing."""
    text = text if again else "[metal::malloc] Attempting to allocate too much"
    new, extra, ids = make("generic")
    want, _ = run_broken(new, _requests(ids, extra), monkeypatch, lambda n, d: None)
    driver, restarted = new(), []

    class Apc:
        def flush_deferred_checkpoints(self):
            raise RuntimeError(text)

    impl, restart = driver._step_impl, driver.recovery._restart

    def step():
        if len(driver.batch.rows) == 3 and not restarted and not flushed:
            flushed.append(1)
            driver._flush_pending([Apc()])
        return impl()

    flushed: list = []
    driver._step_impl = step
    driver.recovery._restart = lambda row: (restarted.append(row), restart(row))
    assert drive(driver, _requests(ids, extra)) == want
    assert flushed and len(restarted) == (3 if again else 0)


def _manager():
    from yunshu_engine.apc_manager import YunshuAPCManager

    m = YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 1, "checkpoint_interval_tokens": 16},
    )
    m._memory_headroom = lambda: 64 << 30  # not the host's business here
    m.exact_cache_min_tokens = 4
    return m


@pytest.mark.parametrize("kind", ["generic", "dense", "flash_next", "flash_next_mtp"])
def test_the_prefix_cache_after_a_failure(make, monkeypatch, kind):
    """The rows start again from the prefix cache; the next turns, served from it, answer as without it."""
    from yunshu_engine.round_driver import replay

    new, extra, ids = make(kind)
    ids = [list(i) * 3 for i in ids[:2]]
    turns = [i + [3, 9, 4, 7, 5] for i in ids] + ids

    def build():
        d = new()
        d._apc_manager = d.apc = _manager()
        return d

    cold = drive(new(), _requests(turns, extra))
    want, probe = run_broken(
        build, _requests(ids, extra), monkeypatch, lambda n, d: None
    )
    restored = 0
    for at in range(0, len(probe.names), 13):
        replay.clear()
        driver = build()
        fire = lambda n, d, at=at: TIMEOUT if n == at else None  # noqa: E731
        with Breaker(driver, fire).installed(monkeypatch):
            out, failed, _ = drive(driver, _requests(ids, extra))
        assert not any(out[h] for h in failed), at
        assert all(out[h] == want[0][h] for h in out if h not in failed), at
        stats = driver._apc_manager.stats
        before = stats.restored_tokens
        assert drive(driver, _requests(turns, extra))[0] == cold[0], at
        restored += stats.restored_tokens - before
    assert restored


def _reply_store(driver):
    """What the runner's reply cache does, at once: the finished row's cache goes into the prefix cache."""
    kept: list = []

    def keep(row):
        cells = [*row.cache, *(getattr(row, "head_cache", None) or [])]
        n = next(int(c.offset) for c in row.cache if hasattr(c, "offset"))
        ok = row.apc.manager.store_exact_cache(
            row.context[:n], cells, extra_hash=row.salt, _any_length=True
        )
        kept.append((row.req.handle, len(driver.rows), ok))
        return False

    driver.finish_hook = keep
    return kept


@pytest.mark.parametrize(
    "stride", [11, pytest.param(1, marks=pytest.mark.slow)], ids=["some", "every"]
)
@pytest.mark.parametrize("text", [TIMEOUT, OOM], ids=["timeout", "oom"])
@pytest.mark.parametrize("kind", ["generic", "dense", "flash_next", "flash_next_mtp"])
def test_a_reply_stored_beside_running_rows(make, monkeypatch, kind, text, stride):
    """Replies end and are stored while others run; a failure at any point, that copy included, changes no token, now or in the
    next turns, which start from the stored replies."""
    from yunshu_engine.round_driver import replay

    new, extra, ids = make(kind)

    def build():
        d = new()
        d._apc_manager = d.apc = _manager()
        return d

    def turns(replies):
        return [[*i, *(t for t, _ in replies[h]), 3, 9] for h, i in enumerate(ids[:3])]

    clean = build()
    kept = _reply_store(clean)
    probe = Breaker(clean, lambda n, d: None)
    with probe.installed(monkeypatch):
        want = drive(clean, _requests(ids[:3], extra))
    assert any(ok and beside for _, beside, ok in kept)
    next_turns = turns(want[0])
    later = drive(clean, _requests(next_turns, extra))[0]
    entries = {
        (e.token_ids, e.extra_hash): e for e in clean._apc_manager._exact_cache.values()
    }
    for at in range(0, len(probe.names), stride):
        replay.clear()
        driver = build()
        _reply_store(driver)
        fire = lambda n, d, at=at: text if n == at else None  # noqa: E731
        with Breaker(driver, fire).installed(monkeypatch):
            out, failed, _ = drive(driver, _requests(ids[:3], extra))
        where = (at, probe.names[at])
        assert not any(out[h] for h in failed), where
        assert all(out[h] == want[0][h] for h in out if h not in failed), where
        if not failed:
            assert drive(driver, _requests(next_turns, extra))[0] == later, where
        for e in driver._apc_manager._exact_cache.values():
            good = entries.get((e.token_ids, e.extra_hash))
            for a, b in zip(
                e.prompt_cache, good.prompt_cache if good else (), strict=False
            ):
                n = getattr(a, "offset", None)
                for x, y in (
                    [(a.keys, b.keys), (a.values, b.values)]
                    if getattr(a, "keys", None) is not None
                    else zip(
                        getattr(a, "cache", ()), getattr(b, "cache", ()), strict=False
                    )
                ):
                    if x is None or y is None:
                        continue
                    if n is not None and x.ndim == 4:
                        x, y = x[..., : int(n), :], y[..., : int(n), :]
                    off = mx.abs(x.astype(mx.float32) - y.astype(mx.float32))
                    assert float(off.max().item()) < 0.02, (*where, len(e.token_ids))


def test_background_work_of_the_other_driver_waits_first():
    """Through ``BatchRunner``, whose background requests have a driver of their own: a person's request does not fit beside
    one, so the background one waits and both answer in full (F4)."""
    from tests.support.driver_runner import driver_runner

    model = tiny_dense()

    def answers(short):
        runner = driver_runner(model)
        runner._schedule = lambda: None
        runner._apc_admit = lambda ids: False
        low = runner._new_job(prompt(18), max_tokens=60)
        low.priority = -1
        runner._pending.append(low)
        for _ in range(12):
            runner._drive_slice_body(False)
        background = runner._background_driver
        assert background.rows and low.out.qsize()
        real, fired, waited = runner.driver.batch.forward, [], []

        def forward(*a):
            if short and background.rows:
                fired.append(1)
                raise RuntimeError(OOM)
            waited.append(len(background.recovery.paused))
            return real(*a)

        runner.driver.batch.forward = forward
        me = runner._new_job(prompt(11, salt=3), max_tokens=12)
        runner._pending.append(me)
        for _ in range(2000):
            if me.terminal and low.terminal:
                break
            runner._drive_slice_body(False)
            background.recovery.paused and setattr(
                background.recovery.paused[0], "paused_at", 0.0
            )
        got = []
        for j in (me, low):
            items = [j.out.get_nowait() for _ in range(j.out.qsize())]
            got.append([i[0] if isinstance(i, tuple) else i for i in items])
        return got, len(fired), waited

    want, _, _ = answers(False)
    got, fired, waited = answers(True)
    assert [len(t) for t in want] == [13, 61]  # and the mark of the end
    assert got == want and fired == 1 and set(waited) == {1}


def test_background_work_alone_waits_for_the_person_instead_of_ending(
    make, monkeypatch, clock
):
    new, extra, ids = make("generic")
    want, _ = run_broken(new, _requests(ids[:1], extra), monkeypatch, lambda n, d: None)
    driver, person = new(), [1]
    driver.yields_to = lambda: bool(person)
    fire = lambda n, d: OOM if person and _late(3)(d) else None  # noqa: E731
    out: list = []
    with Breaker(driver, fire).installed(monkeypatch) as breaker:
        driver.add(_requests(ids[:1], extra)[0])
        for step in range(400):
            out += [e.token for e in driver.step()]
            assert not driver.failed
            if step == 200:
                assert driver.recovery.paused
                person.clear()
    assert out == [t for t, _ in want[0][0]] and breaker.fired == 1
