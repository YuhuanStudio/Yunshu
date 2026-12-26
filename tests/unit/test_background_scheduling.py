"""Background rows: they pause beside interactive work, keep the prefix cache, and give their memory up."""

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from tests.support.vlm_runner_batching_support import FakeDriver  # noqa: F401
from tests.support.vlm_runner_batching_support import runner as _runner  # noqa: F401
from yunshu_engine import batch_runner as vbr
from yunshu_engine import memory_ledger
from yunshu_engine.memory_admission import MemoryBusyError
from yunshu_engine.serving.work_scheduler import Presence, WorkClass
from yunshu_gateway import admission


@pytest.fixture
def title():
    return json.loads(
        (
            Path(__file__).parents[1] / "fixtures/background/opencode_title.json"
        ).read_text()
    )


def test_captured_title(title):
    assert admission.title_request(title)


@pytest.mark.parametrize("change", ["tools", "system", "role", "model", "budget"])
def test_near_matches_stay_interactive(title, change):
    if change == "tools":
        title["tools"] = [{"type": "function"}]
    elif change == "system":
        title["messages"][0]["content"] += " Answer the question too."
    elif change == "role":
        title["messages"][-1]["role"] = "assistant"
    elif change == "model":
        title["model"] = "claude-haiku"
    else:
        title["max_tokens"] = 1
    assert not admission.title_request(title)


@pytest.fixture(autouse=True)
def presence(monkeypatch):
    """This test's own view of the process: runners other tests left behind do not count."""
    fresh = Presence()
    fresh.YIELD_EVERY_S = 0.0
    monkeypatch.setattr(vbr, "PRESENCE", fresh)
    monkeypatch.setattr(memory_ledger, "PRESENCE", fresh)
    return fresh


@pytest.fixture
def runner(_runner):  # noqa: F811
    """A runner whose primary and background drivers are fakes (background rows never join the primary)."""
    _runner._background_driver = FakeDriver()
    return _runner


def job(priority):
    request = vbr._Job(
        ids=[1, 2],
        max_tokens=2,
        greedy=True,
        sampling=None,
        use_draft=False,
        logprobs=False,
        top_logprobs=0,
        processors=[],
        prompt_kwargs={},
        salt=None,
        seed=None,
        cancel_event=None,
        stats=vbr.RunStats(),
    )
    request.priority = priority
    return request


def test_pending_primary_precedes_background_without_dropping(runner):
    bg, main = job(-1), job(0)
    runner._submit(bg)
    runner._submit(main)
    runner._drive_slice(resubmit=False)
    assert main.stats.generated == 1
    assert bg.stats.generated == 0
    assert bg in runner._pending
    runner._drive_slice(resubmit=False)
    assert main.stats.generated == 2
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 1
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 2
    assert not runner.busy()


def test_active_background_pauses_and_resumes_exact_state(runner):
    bg = job(-1)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 1
    main = job(0)
    runner._submit(main)
    runner._drive_slice(resubmit=False)
    assert main.stats.generated == 1
    assert bg.stats.generated == 1
    runner._drive_slice(resubmit=False)
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 2
    assert [bg.out.get()[0], bg.out.get()[0]] == [1, 2]


def test_paused_background_cancel_releases_row(runner):
    bg = job(-1)
    bg.cancel_event = threading.Event()
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    main = job(0)
    runner._submit(main)
    bg.cancel_event.set()
    runner._drive_slice(resubmit=False)
    assert bg.stats.finish_reason == "cancel"
    assert bg.stats.generated == 1
    assert len(runner._background_driver.removed) == 1
    assert main.stats.generated == 1


def test_round_driver_background_never_joins_primary_driver(runner, monkeypatch):

    class Driver:
        head = None
        can_draft = False
        chunk = 2048

        def __init__(self):
            self.rows = []
            self.steps = 0

        def add(self, req):
            self.rows.append(SimpleNamespace(req=req, done=0, hit=0))
            return 0

        def step(self):
            self.steps += bool(self.rows)
            return []

        def remove(self, handle):
            self.rows = [r for r in self.rows if r.req.handle is not handle]

    runner.driver = Driver()
    runner._background_driver = Driver()
    bg = job(-1)
    bg.prompt_kwargs = None
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert runner._background_driver.steps == 1
    main = job(0)
    main.prompt_kwargs = None
    runner._submit(main)
    runner._drive_slice(resubmit=False)
    assert runner._background_driver.steps == 1
    assert runner.driver.steps == 1
    assert runner.driver.rows[0].req.handle is main
    main.abandoned = True
    runner._drive_slice(resubmit=False)
    runner._drive_slice(resubmit=False)
    assert runner._background_driver.steps == 2


def test_tracker_transfers_priority_to_worker_event():
    from yunshu_engine.request_tracker import RequestTracker, current_request_info
    from yunshu_gateway.x_yunshu import RequestInfo

    info = RequestInfo("i8", "POST", "/v1/chat/completions", work=WorkClass(-1))
    token = current_request_info.set(info)
    try:
        generation = RequestTracker().register("i8-generation", "m")
        assert generation.cancel_event.work.background
    finally:
        current_request_info.reset(token)


def test_pending_background_cancel_does_not_wait_for_primary(runner):
    bg, main = job(-1), job(0)
    bg.cancel_event = threading.Event()
    runner._submit(bg)
    runner._submit(main)
    runner._drive_slice(resubmit=False)
    bg.cancel_event.set()
    runner._drive_slice(resubmit=False)
    assert bg.stats.finish_reason == "cancel"
    assert bg.stats.generated == 0
    assert bg not in runner._pending
    assert bg.out.get_nowait() is vbr._DONE


def test_background_does_not_train_apc_cost_model(runner):
    observed = []
    runner.apc_manager = SimpleNamespace(
        disk=SimpleNamespace(observe_prefill=lambda *args: observed.append(args))
    )
    bg = job(-1)
    bg.stats.t_admit, bg.stats.t_first = 1, 2
    runner._observe_prefill(bg)
    assert observed == []
    main = job(0)
    main.stats.t_admit, main.stats.t_first = 1, 2
    runner._observe_prefill(main)
    assert observed == [(2, 1)]


def test_queue_position_does_not_put_agent_behind_title(monkeypatch):
    from yunshu_gateway.x_yunshu import RequestInfo, queue_snapshot, registry

    bg = RequestInfo(
        "bg", "POST", "/v1/chat/completions", arrived=1, work=WorkClass(-1)
    )
    older = RequestInfo("older", "POST", "/v1/chat/completions", arrived=0)
    newer = RequestInfo("newer", "POST", "/v1/chat/completions", arrived=2)
    monkeypatch.setattr(registry, "active", lambda: [bg, older, newer])
    assert queue_snapshot(newer)[0] == 1
    assert queue_snapshot(older)[0] == 0
    assert queue_snapshot(bg)[0] == 2


def test_background_waits_for_request_still_preparing(runner):
    runner.inflight = lambda: (
        2
    )  # background plus a primary not submitted to the runner yet
    bg = job(-1)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert bg.stats.t_admit == 0
    assert bg in runner._pending
    runner.inflight = lambda: 1  # the other request left
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 1
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 2


def test_fingerprint_survives_real_gateway_schema(title):
    from yunshu_gateway.wire.parsers.openai_chat import ChatCompletionRequest

    validated = ChatCompletionRequest.model_validate(title)
    assert admission.title_request(validated.model_dump())


def test_background_driver_is_the_main_recipe_with_its_prefix_cache(
    runner, monkeypatch
):
    """The background driver keeps the main layer's init arguments (the prefill-only admission room), the row
    drafters, draft width and plan, shares the bound blocks, and reads and writes the same prefix cache."""
    from yunshu_engine.round_driver import composed
    from yunshu_engine.round_driver import driver as rd

    made = {}

    class Layer:
        def __init__(self, adapter, lm, **kw):
            made["layer"] = (adapter, lm, kw)

    class Driver:
        def __init__(self, model, **kw):
            made["driver"] = kw

    monkeypatch.setattr(composed, "ComposedLayer", Layer)
    monkeypatch.setattr(rd, "RoundDriver", Driver)
    room, cache = object(), object()
    main_layer = SimpleNamespace(adapter="adapter", init_kw={"prefill_only_room": room})
    runner.driver = SimpleNamespace(
        layer=main_layer,
        lm="lm",
        plan="plan",
        chunk=512,
        row_drafters="rows",
        max_draft=5,
        kv_format="bf16",
        _apc_manager=cache,
        _plan_manager=cache,
    )
    runner.drafter, runner.draft_kind = None, None
    runner._build_background_driver()
    adapter, lm, kw = made["layer"]
    assert (adapter, lm) == ("adapter", "lm")
    assert kw["prefill_only_room"] is room and kw["share_bound"] is main_layer
    d = made["driver"]
    assert d["apc"] is cache and d["row_drafters"] == "rows" and d["max_draft"] == 5
    assert d["plan"] == "plan" and d["chunk"] == 512 and d["plain_verify"] is True


def test_background_row_uses_the_prefix_cache_marked_as_background(runner):
    from yunshu_engine import apc_manager

    runner.apc_manager = SimpleNamespace(take_lookup=lambda *a, **k: None)
    seen = []
    add = runner._background_driver.add
    runner._background_driver.add = lambda req: (
        (
            seen.append((req.use_apc, apc_manager._BACKGROUND.get())),
            add(req),
        )[1]
        or 0
    )
    bg = job(-1)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert seen == [(True, True)]
    assert not apc_manager._BACKGROUND.get()


def test_background_store_is_not_protected_as_a_live_conversation():
    from yunshu_engine.apc_manager import YunshuAPCManager, background_row

    manager = object.__new__(YunshuAPCManager)
    with background_row():
        manager._note_fresh_tip(1)
    manager._note_fresh_tip(2)
    assert not manager._is_fresh_tip(1)
    assert manager._is_fresh_tip(2)


@pytest.fixture
def other_runner():
    """Another loaded model's runner in the same process."""
    r = vbr.BatchRunner(SimpleNamespace(language_model=object()), processor=None)
    r.driver = FakeDriver()
    return r


def test_background_rows_pause_for_another_models_chat(runner, other_runner):
    bg, chat = job(-1), job(0)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 1
    other_runner._submit(chat)
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 1
    assert runner._resting  # nothing to do here: the next look is not immediate
    other_runner._drive_slice(resubmit=False)
    other_runner._drive_slice(resubmit=False)
    assert chat.stats.generated == 2
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 2


def test_waiting_background_request_never_ages_into_a_running_chat(runner):
    bg, chat = job(-1), job(0)
    runner._submit(chat)
    runner._submit(bg)
    bg.last_service -= 3600
    runner._drive_slice(resubmit=False)
    assert bg in runner._pending
    assert bg.stats.queue_reason == "background"
    runner._drive_slice(resubmit=False)
    runner._drive_slice(resubmit=False)
    assert bg.stats.queue_reason is None and bg.stats.generated == 1


def _hold_while_background_runs(runner, monkeypatch):
    """The memory gate of a full machine: an interactive request fits only when no background row holds memory."""

    def wait(self, held, active):
        full = self.holds_background()
        hold = held.priority >= 0 and full
        held.stats.queue_reason = "memory" if hold else None
        return hold

    monkeypatch.setattr(vbr.BatchRunner, "_memory_wait", wait)


def test_held_chat_takes_the_memory_of_a_background_row_that_sent_nothing(
    runner, monkeypatch
):
    _hold_while_background_runs(runner, monkeypatch)
    step, runner._background_driver.step = runner._background_driver.step, lambda: []
    bg, chat = job(-1), job(0)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)  # prefilling: no token yet
    assert id(bg) in runner._driver_jobs
    runner._background_driver.step = step
    runner._submit(chat)
    runner._drive_slice(resubmit=False)
    assert runner._background_driver.removed == [bg]
    assert bg in runner._pending and not bg.terminal
    runner._drive_slice(resubmit=False)
    runner._drive_slice(resubmit=False)
    assert chat.stats.generated == 2
    runner._drive_slice(resubmit=False)
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 2 and bg.stats.finish_reason == "length"


def test_a_background_row_whose_client_has_tokens_is_paused_for_a_held_chat(
    runner, monkeypatch
):
    """Nothing of its reply is lost: it goes on from its last token when the chat is over."""
    _hold_while_background_runs(runner, monkeypatch)
    bg, chat = job(-1), job(0)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 1
    runner._submit(chat)
    runner._drive_slice(resubmit=False)
    assert not bg.terminal and not runner.holds_background()
    for _ in range(4):
        runner._drive_slice(resubmit=False)
    assert chat.stats.generated == 2 and bg.stats.finish_reason == "length"
    assert [bg.out.get_nowait()[0] for _ in range(2)] == [1, 2]


def test_a_row_that_cannot_start_again_ends_with_the_retryable_error(
    runner, monkeypatch
):
    """Its speech model has read the prompt, or a processor of its own cannot go back."""
    _hold_while_background_runs(runner, monkeypatch)
    bg, chat = job(-1), job(0)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    runner._background_driver.recovery.give_way = lambda handle: False
    runner._submit(chat)
    runner._drive_slice(resubmit=False)
    assert bg.out.get_nowait()[0] == 1
    error = bg.out.get_nowait()
    assert isinstance(error, MemoryBusyError) and error.retry_after_s > 0
    runner._drive_slice(resubmit=False)
    assert chat.stats.generated == 1


def test_one_background_row_is_given_up_at_a_time_newest_first(runner, monkeypatch):
    def wait(self, held, active):
        holding = [j for j in self._driver_jobs.values() if not vbr._gave_way(j)]
        hold = held.priority >= 0 and len(holding) > 1
        held.stats.queue_reason = "memory" if hold else None
        return hold

    monkeypatch.setattr(vbr.BatchRunner, "_memory_wait", wait)
    old, new, chat = job(-1), job(-1), job(0)
    for j in (old, new):
        j.max_tokens = 50
        runner._submit(j)
        runner._drive_slice(resubmit=False)
    runner._submit(chat)
    for _ in range(3):
        runner._drive_slice(resubmit=False)
    assert vbr._gave_way(new) and not vbr._gave_way(old)
    assert chat.stats.generated == 2


def test_held_chat_takes_the_memory_of_another_models_background_row(
    runner, other_runner
):
    bg, chat = job(-1), job(0)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    chat.stats.queue_reason = "memory"
    other_runner._pending.append(chat)
    runner._drive_slice(resubmit=False)
    assert vbr._gave_way(bg) and not runner.holds_background()


def test_requeued_row_carries_its_guide_once(runner):
    from yunshu_engine.tool_call_grammar import ToolCallProcessor

    bg = job(-1)
    bg.processors = [object.__new__(ToolCallProcessor)]
    runner._forget_admission(bg)
    assert bg.processors == []


def test_requeued_row_is_estimated_as_if_it_had_just_arrived(runner):
    """What the last admission took off or added must not leak into the next estimate."""
    fresh, bg = job(-1), job(-1)
    bg.mem_est = 5
    bg.adopted_tokens, bg.adopt_saved = 7, 8
    bg.adopt_probe, bg.adopt_state = (7, 8), object()
    bg.__dict__.update(_wait=(fresh, 1, (0, False), 0.0), _wait_over=True)
    bg.mem_held_at, bg.reference_only = 9.0, True
    runner._forget_admission(bg)
    fields = [f for f in vars(fresh) if f.startswith(("mem_", "adopt", "shared"))]
    assert len(fields) >= 6
    for name in [*fields, "reference_only", "driver"]:
        assert getattr(bg, name) == getattr(fresh, name), name
    assert "_wait" not in bg.__dict__ and "_wait_over" not in bg.__dict__


def test_new_request_ends_the_rest_of_a_paused_runner(runner, other_runner):
    """With an executor, paused rows look again after ``REST_S``; a request that arrives meanwhile does not wait."""
    submitted = []
    runner._executor = SimpleNamespace(submit=lambda fn, *a: submitted.append(fn))
    runner.REST_S = 60.0
    other_runner._pending.append(job(0))
    bg = job(-1)
    runner._submit(bg)
    assert len(submitted) == 1
    submitted.pop()()
    assert submitted == [] and runner._rest is not None
    runner._submit(job(0))
    assert len(submitted) == 1 and runner._rest is None
    runner._executor = None


def test_restore_of_a_background_request_pauses(runner):
    steps = []
    ticket = SimpleNamespace(ended=False, step=lambda: steps.append(1))
    bg = job(-1)
    bg.__dict__["_restore_ticket"] = ticket
    runner._pending = [bg]
    runner._restore_tickets = [ticket]
    runner._step_restore(True)
    assert steps == []
    runner._step_restore(False)
    assert steps == [1]
    runner._pending = []


def test_the_next_row_is_given_up_only_after_a_new_host_reading(
    runner, presence, monkeypatch
):
    """One stale reading must not cost every background row (review H24 E)."""
    presence.YIELD_EVERY_S = 60.0
    rows = [job(-1), job(-1)]
    for j in rows:
        j.max_tokens = 50
        runner._submit(j)
        runner._drive_slice(resubmit=False)
    with presence.hold():
        for _ in range(4):
            runner._drive_slice(resubmit=False)
    assert [vbr._gave_way(j) for j in rows] == [False, True]


def test_only_rows_are_work_in_progress_not_waiting_requests(runner, presence):
    """The ledger's one definition (``working``): a waiting request of either class is none, a paused row still is (its
    memory comes back), and so is the request being admitted (review H26 D)."""
    ledger = runner.ledger
    runner.register_committed_source("llm:test")
    others = ledger.working(exclude="llm:test")
    seen = []
    admit = runner._background_driver.add
    runner._background_driver.add = lambda req: (
        seen.append(ledger.working()),
        admit(req),
    )[1]
    try:
        bg = job(-1)
        bg.max_tokens = 50
        runner._submit(bg)
        assert ledger.working() == others and runner.busy()
        runner._drive_slice(resubmit=False)
        assert seen == [True]
        with presence.enter():
            assert ledger.working()
    finally:
        runner.close()


class PlanningDriver(FakeDriver):
    """A driver whose rows store one checkpoint at 150 tokens with their first token (``publish``)."""

    def __init__(self, stored, publish=True):
        super().__init__()
        self.stored, self.publish = stored, publish

    def planned_checkpoints(self, handle):
        return 7, [150]

    def will_draft(self, **_):
        return False

    def apc_salt(self, *_):
        return 7

    def step(self):
        if not self.publish:
            return []
        for row in self.rows:
            self.stored.add(tuple(row[0].ids[:150]))
        return super().step()


def _single_flight(runner):
    stored = set()
    runner.singleflight = runner.prefix_invariant = True
    runner.apc_manager = SimpleNamespace(
        checkpoint_ready=lambda ids, salt: tuple(ids) in stored,
        take_lookup=lambda *a, **k: None,
    )
    runner.driver = PlanningDriver(stored)
    runner._background_driver = PlanningDriver(stored, publish=False)

    def request(priority, tail):
        j = job(priority)
        j.ids = list(range(150)) + [tail] * 50
        return j

    return request


def _slices(runner, done, limit=50):
    for _ in range(limit):
        runner._drive_slice(resubmit=False)
        if done():
            return
    raise AssertionError(f"not done after {limit} slices")


def test_chat_does_not_wait_for_a_paused_rows_checkpoint(runner):
    """The row pauses because the chat is here; waiting for its checkpoint hung the chat for good (review H26 A1)."""
    request = _single_flight(runner)
    bg, chat = request(-1, 900), request(0, 901)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert [x[0] for x in runner._prefix_producers] == [bg]
    runner._submit(chat)
    _slices(runner, lambda: chat.terminal)
    assert chat.stats.generated == 2


def test_a_requeued_row_does_not_wait_for_its_own_checkpoint(runner, presence):
    """Review H26 A2."""
    request = _single_flight(runner)
    bg = request(-1, 900)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    with presence.hold():
        runner._drive_slice(resubmit=False)
    assert bg in runner._pending and runner._prefix_producers == []
    runner._background_driver.publish = True
    _slices(runner, lambda: bg.terminal)
    assert bg.stats.generated == 2


def test_a_waiting_background_request_counts_its_pause_as_no_stall(
    runner, presence, monkeypatch
):
    """Leader and follower are paused together: the follower used to give up on return and prefill the prefix itself."""
    request = _single_flight(runner)
    lead, follow = request(-1, 900), request(-1, 901)
    now = [1000.0]
    monkeypatch.setattr(vbr.time, "monotonic", lambda: now[0])
    runner._submit(lead)
    runner._submit(follow)
    runner._drive_slice(resubmit=False)
    assert follow in runner._pending and "_wait" in follow.__dict__
    with presence.enter():
        for _ in range(4):
            now[0] += 60
            runner._drive_slice(resubmit=False)
    now[0] += 1
    runner._drive_slice(resubmit=False)
    assert follow in runner._pending and "_wait_over" not in follow.__dict__
    now[0] += (
        runner.PREFIX_WAIT_STALL_S + 1
    )  # a leader that stands still by itself is given up as before
    runner._drive_slice(resubmit=False)
    assert follow not in runner._pending


def test_a_model_that_must_go_ends_its_background_requests(runner):
    """Row, queued request, and nothing of the user's: each ends with the retryable error (going on later would
    keep the model)."""
    row, queued, chat = job(-1), job(-1), job(0)
    row.max_tokens = 50
    runner._submit(row)
    runner._drive_slice(resubmit=False)
    assert id(row) in runner._driver_jobs
    runner._submit(chat)
    runner._submit(queued)
    runner.end_background()
    runner._drive_slice(resubmit=False)
    for ended in (row, queued):
        assert ended.terminal
        said = [ended.out.get_nowait() for _ in range(ended.out.qsize())]
        (error,) = [x for x in said if isinstance(x, Exception)]
        assert isinstance(error, MemoryBusyError)
        assert error.retry_after_s > 0
    assert not runner.holds_background()
    assert not any(isinstance(x, Exception) for x in list(chat.out.queue))


def test_a_main_request_is_admitted_before_waiting_subagents_and_all_finish(runner):
    """B-531: the user's conversation waits for its subagents, so they are only ordered, never paused or ended."""
    admitted = []
    admit = runner._admit
    runner._admit = lambda j, alone: (admitted.append(j), admit(j, alone))
    subs = [job(0) for _ in range(3)]
    for j in subs:
        j.subagent = True
    main = job(0)
    for j in (*subs, main):
        runner._submit(j)
    _slices(runner, lambda: all(j.terminal for j in (*subs, main)))
    assert admitted == [main, *subs]
    for j in (*subs, main):
        assert j.stats.generated == 2
        assert not any(isinstance(x, Exception) for x in list(j.out.queue))


def test_a_subagent_is_not_overtaken_for_ever(runner):
    now = vbr.time.perf_counter()
    old, young, main = job(0), job(0), job(0)
    old.subagent = young.subagent = True
    old.queued, young.queued, main.queued = now - 11, now - 1, now
    # the main stands first in the list: it was looked at first in the slices before
    order = vbr.POLICY.admission_order([main, old, young], now)
    assert order == [old, main, young]


def test_an_admitted_subagent_keeps_its_place_beside_the_main(runner, presence):
    sub, main = job(0), job(0)
    sub.subagent = True
    sub.max_tokens = main.max_tokens = 50
    runner._submit(sub)
    runner._drive_slice(resubmit=False)
    runner._submit(main)
    with presence.hold():  # memory is wanted, and the server is busy
        before = sub.stats.generated
        for _ in range(3):
            runner._drive_slice(resubmit=False)
    assert id(sub) in runner._driver_jobs and sub.stats.generated > before


def test_a_restore_shared_with_a_chat_goes_on(runner):
    steps = []
    ticket = SimpleNamespace(ended=False, step=lambda: steps.append(1))
    bg, chat = job(-1), job(0)
    for j in (bg, chat):
        j.__dict__["_restore_ticket"] = ticket
    runner._pending = [bg, chat]
    runner._restore_tickets = [ticket]
    runner._step_restore(True)
    assert steps == [1]
    runner._pending = []


def test_a_held_chat_over_a_paused_row_leaves_the_thread_alone(
    runner, presence, monkeypatch
):
    """Empty slices back to back would keep the one MLX thread from every other model."""
    _hold_while_background_runs(runner, monkeypatch)
    presence.YIELD_EVERY_S = 60.0
    presence.take_yield()
    bg, chat = job(-1), job(0)
    bg.max_tokens = 50
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert not runner._resting
    runner._submit(chat)
    runner._drive_slice(resubmit=False)
    assert runner._resting


def test_background_memory_never_turns_a_chat_away(runner, presence):
    bg = job(-1)
    bg.max_tokens = 50
    runner.register_committed_source("llm:test")
    try:
        runner._background_driver.live_kv_bytes = lambda: (5 << 30, 0)
        assert not runner.yield_background() and runner.background_bytes() == 0
        runner._submit(bg)
        runner._drive_slice(resubmit=False)
        assert runner.yield_background()
        assert runner.ledger.yieldable_bytes() == 5 << 30
        with presence.hold():
            runner._drive_slice(resubmit=False)
        assert not runner.yield_background() and runner.background_bytes() == 0
    finally:
        runner.close()


def test_a_background_request_does_not_drop_a_conversations_held_reply(
    runner, monkeypatch
):
    from yunshu_engine.apc_manager import background_row

    stored = []
    monkeypatch.setattr(
        vbr.BatchRunner,
        "_flush_decode_cache",
        lambda self: stored.append(self.__dict__.pop("_decode_pending")[1]),
    )
    chat = job(0)
    runner._decode_pending = (None, chat, [], None)
    with background_row():
        assert runner.release_held_decode() == 0
    assert stored == [chat]


@pytest.mark.asyncio
async def test_held_image_request_takes_a_background_rows_memory(runner, presence):
    """Non-text requests are held in the ledger, not in a runner; the paused row must give way to them too."""
    from yunshu_engine.memory_admission import Decision

    bg = job(-1)
    bg.max_tokens = 50
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    ledger = memory_ledger.MemoryLedger()
    ledger.HOLD_POLL_S = 0.0

    def admit(owner, estimate, repeat=False, **_):
        if repeat:
            runner._drive_slice(resubmit=False)  # the runner's own next slice
        return Decision(not runner.holds_background(), "memory")

    async def nothing_to_reclaim(want):
        return 0

    ledger.admit, ledger.areclaim = admit, nothing_to_reclaim
    with presence.enter():
        async with ledger.request("image", 1 << 30):
            assert vbr._gave_way(bg) and not presence.memory_wanted()


def test_a_running_chats_next_chunk_waits_for_background_memory(runner, presence):
    """The chunk check used to let the chunk run as soon as background rows held memory, before any was back. What it asks
    for is asked by the chat's row: it ends with the row, however the row leaves (review H68 A1)."""
    from yunshu_engine.batch_runner import CHUNK_WAIT

    bg, chat = job(-1), job(0)
    bg.max_tokens = 50
    chat.max_tokens = 50
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    gate = SimpleNamespace(
        host=lambda: None,
        chunk_workspace=lambda tokens, total: 1 << 30,
        available=lambda: 0 if runner.holds_background() else 1 << 40,
        held_bytes=lambda: 0,
        forget=lambda: None,
    )

    rows = {}

    def ask(handle):
        runner.memory_gate = gate
        row = rows.setdefault(
            id(handle),
            SimpleNamespace(
                done=8,
                req=SimpleNamespace(ids=[1] * 64, handle=handle),
                memory_wait_until=0.0,
            ),
        )
        try:
            return runner._chunk_refusal(row, 8)
        finally:
            runner.memory_gate = None

    assert isinstance(ask(bg), MemoryBusyError)  # a background row waits for nobody's
    assert not rows[id(bg)].memory_wait_until
    runner._submit(chat)
    runner._drive_slice(resubmit=False)
    assert ask(chat) is CHUNK_WAIT and presence.memory_wanted()
    # the mark the driver orders prompts by: no younger one starts past it (review H71)
    first = rows[id(chat)].memory_wait_until
    assert first > vbr.time.monotonic()
    assert ask(chat) is CHUNK_WAIT and rows[id(chat)].memory_wait_until >= first
    runner._drive_slice(resubmit=False)
    assert vbr._gave_way(bg) and not presence.memory_wanted()
    assert ask(chat) is None and not rows[id(chat)].memory_wait_until

    runner._chunk_short = True
    assert presence.memory_wanted()
    runner._driver_jobs.clear()  # a failed step ends every row
    assert not presence.memory_wanted()


def test_a_new_background_turn_waits_out_the_quiet_time(runner, presence, monkeypatch):
    presence.spoke()  # a person's request has just ended
    bg = job(-1)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 0 and bg.stats.queue_reason == "background"
    assert runner._resting  # nothing to run: the thread is left alone
    monkeypatch.setenv("YUNSHU_BACKGROUND_LINGER_S", "0")
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 1


def test_somebody_who_comes_during_admission_goes_first(runner, presence, monkeypatch):
    bg = job(-1)
    admit = runner._admit
    held = []

    def slow_admit(job, alone):
        admit(job, alone)
        held.append(presence.enter())  # arrives while the restore is at work

    monkeypatch.setattr(runner, "_admit", slow_admit)
    runner._submit(bg)
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 0  # admitted, and no step is made in front of them
    held[0].leave()
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 1


@pytest.mark.parametrize(
    "rate, atom", [(2560.0, 256), (640.0, 64), (10.0, 64), (1e9, 2048)]
)
def test_a_background_prefill_step_is_short_and_on_the_grid(rate, atom):
    from yunshu_engine.round_driver.driver import RoundDriver

    driver = RoundDriver.__new__(RoundDriver)
    driver.span_s, driver._paced_rate, driver.long_chunk = 0.1, rate, 2048
    assert driver._paced_atom() == atom


def _driver(span_s, split=False, name="generic"):
    from yunshu_engine.round_driver.driver import RoundDriver

    driver = RoundDriver.__new__(RoundDriver)
    driver.span_s, driver.plan_split = span_s, split
    exact = name != "flash_next"  # what the manifests declare (test below)
    driver.layer = SimpleNamespace(name=name, caps=SimpleNamespace(exact_cuts=exact))
    driver.chunk, driver.long_chunk, driver.long_from = 512, 2048, 1 << 60
    driver.idle_budget = 2048
    driver._paced_rate = 640.0
    return driver


@pytest.mark.parametrize(
    "split, name", [(False, "generic"), (False, "qwen3_5"), (True, "flash_next")]
)
def test_where_the_cuts_decide_the_bits_background_reads_as_interactive(split, name):
    """Small steps would give those layers other bits (Qwen4 at 256 tokens: the quality gate did not pass it)."""
    for decoding in (False, True):
        behind = _driver(0.1, split, name)._prefill_plan(decoding)
        ahead = _driver(None, split, name)._prefill_plan(decoding)
        assert behind[0] == ahead[0] and behind[1](0) == ahead[1](0)


@pytest.mark.parametrize(
    "arch, exact",
    [("qwen35", True), ("qwen4", False), ("generic", False), ("dense", False)],
)
def test_the_layers_declare_whether_a_cut_changes_bits(arch, exact):
    from yunshu_engine.arch.manifest import caps_view
    from yunshu_engine.arch.registry import load

    assert caps_view(load(arch).MANIFEST)["exact_cuts"] is exact


def test_the_packed_layer_is_paced_in_the_background_only():
    budget, atom = _driver(0.1, True, "qwen3_5")._prefill_plan(False)
    assert (budget, atom(0)) == (64, 64)
    budget, atom = _driver(None, True, "qwen3_5")._prefill_plan(False)
    assert (budget, atom(0)) == (2048, 512)


def test_only_the_background_rows_are_paced():
    from yunshu_engine.round_driver.driver import RoundDriver

    assert RoundDriver.span_s is None


@pytest.mark.parametrize("since, span", [(1.0, 0.1), (601.0, 0.3)])
def test_the_steps_are_longer_when_nobody_has_been_here(runner, presence, since, span):
    presence.spoke()
    presence.spoke_at -= since
    driver = SimpleNamespace()
    runner._pace_background(driver)
    assert driver.span_s == span


def test_a_restore_of_a_persons_own_prompt_is_not_rested_beside_a_waiting_turn(
    runner, presence, monkeypatch
):
    """Y1: their long prompt is restored one step a slice; a resting runner would add 20 ms to every step."""
    presence.spoke()
    bg = job(-1)
    runner._submit(bg)
    ticket = SimpleNamespace(ended=False, step=lambda: None, release=lambda: None)
    monkeypatch.setattr(runner, "_restore_tickets", [ticket], raising=False)
    runner._drive_slice(resubmit=False)
    assert bg.stats.generated == 0 and not runner._resting
    runner._restore_tickets = []
    runner._drive_slice(resubmit=False)
    assert runner._resting  # nothing but the waiting turn: the thread is left alone
