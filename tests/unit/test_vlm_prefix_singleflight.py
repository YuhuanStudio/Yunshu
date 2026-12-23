"""Waiters remain on CPU until a producer can publish a complete checkpoint."""

import threading
from types import SimpleNamespace

from yunshu_engine import engagement
from yunshu_engine.batch_runner import BatchRunner, RunStats, _Job


def job(ids, *, salt=7, cancel=None):
    return _Job(
        ids=ids,
        max_tokens=8,
        greedy=True,
        sampling=None,
        use_draft=False,
        logprobs=False,
        top_logprobs=0,
        processors=[],
        prompt_kwargs={},
        salt=salt,
        seed=None,
        cancel_event=cancel,
        stats=RunStats(),
    )


def runner():
    return BatchRunner(object(), object(), apc_manager=SimpleNamespace())


def test_shared_prefix_waits_but_unrelated_or_other_media_does_not():
    r = runner()
    a = job(list(range(9000)))
    b = job(list(range(8500)) + [99999])
    r._prefix_producers = [(a, [8192])]
    assert r._prefix_wait(b)
    assert not r._prefix_wait(job(b.ids, salt=8))
    assert not r._prefix_wait(job([99999] * 9000))


def test_cancel_error_and_completed_prefill_release_waiter():
    r = runner()
    ev = threading.Event()
    a = job(list(range(9000)), cancel=ev)
    b = job(a.ids)
    r._prefix_producers = [(a, [8192])]
    ev.set()
    assert not r._prefix_wait(b)
    ev.clear()
    a.terminal = True
    assert not r._prefix_wait(b)
    a.terminal = False
    a.stats.t_first = 1.0
    assert not r._prefix_wait(b)


def test_small_shared_prefix_has_no_wait():
    r = runner()
    a = job(list(range(9000)))
    r._prefix_producers = [(a, [8192])]
    assert not r._prefix_wait(job(list(range(100)) + [99999]))


def test_prefill_progress_is_not_a_publication_receipt():
    r = runner()
    ready = [False]
    r.apc_manager.checkpoint_ready = lambda *args: ready[0]
    a = job(list(range(9000)))
    b = job(a.ids)
    a.stats.prefill_done = 8192
    r._prefix_producers = [(a, [8192])]
    assert r._prefix_wait(b)
    ready[0] = True
    assert r._prefix_wait(b)  # the receipt is asked once per point
    a.stats.t_first = 1.0
    assert not r._prefix_wait(b)


def test_wait_is_taken_only_while_the_producer_is_within_twice_what_is_gained():
    r = runner()
    a = job(list(range(40000)))
    r._prefix_producers = [(a, [8192])]

    def waits():  # a new follower each time: a wait once taken is not judged again
        # shares 9000 tokens, checkpoint at 8192
        return r._prefix_wait(job(list(range(9000)) + [99999]))

    assert not waits()  # 40000 to go: prefill the 8192 now
    a.stats.prefill_done = 40000 - 2 * 8192
    assert waits()
    a.stats.prefill_done -= 1
    assert not waits()
    # the leader restored 4096, so can this request: only 4096 are to be gained
    a.stats.cached_tokens, a.stats.prefill_done = 4096, 40000 - 4096 - 2 * 4096
    assert waits()
    a.stats.prefill_done -= 1
    assert not waits()


def test_driver_job_registers_its_planned_checkpoints_as_a_producer():
    """The round driver owns its APC: a driver job is a single-flight producer of the
    checkpoints its row plans (published after its first token), so a same-prefix waiter waits."""
    r = runner()
    a = job(list(range(9000)))
    a.stats.used_apc = True
    a.cache_store = True
    drv = SimpleNamespace(
        planned_checkpoints=lambda h: (123, [8192]) if h is a else None
    )
    a.driver = drv
    r._driver_jobs[id(a)] = a
    r._track_prefix_producer(a)
    assert r._prefix_producers == [(a, [8192])] and a.apc_salt == 123
    b = job(list(range(8500)) + [99999])
    assert r._prefix_wait(b)
    # nothing planned (no APC / no checkpoints): no producer
    r2 = runner()
    c = job(list(range(9000)))
    c.stats.used_apc = c.cache_store = True
    c.driver = SimpleNamespace(planned_checkpoints=lambda h: None)
    r2._driver_jobs[id(c)] = c
    r2._track_prefix_producer(c)
    assert r2._prefix_producers == []


def test_driver_row_with_a_grammar_dead_end_fails_alone():
    """Fault isolation on the driver path: a row whose processor recorded a fault gets the
    error as its terminal and leaves the driver; the other row's token is still delivered."""
    r = runner()
    bad = job(list(range(4)))
    good = job(list(range(5)))
    fault = RuntimeError("grammar dead end")
    bad.processors = [SimpleNamespace(fault=fault)]
    removed = []
    from yunshu_engine.round_driver.driver import Event

    events = [Event(bad, 1), Event(good, 2), Event(bad, 3)]
    drv = SimpleNamespace(
        rows=[],
        can_draft=False,
        step=lambda: events,
        remove=removed.append,
        flush_checkpoints=lambda: None,
    )
    bad.driver = good.driver = drv
    r.driver = drv
    r._driver_jobs = {id(bad): bad, id(good): good}
    r._note_driver_prefill = lambda driver=None: None
    r._step_driver()
    assert removed == [bad] and id(bad) not in r._driver_jobs
    assert bad.terminal and good.stats.generated == 1 and not good.terminal
    assert bad.out.get_nowait() is fault
    assert bad.out.empty()
    assert good.out.get_nowait() == (2, None)


def test_a_wait_is_counted_once_per_request():
    r = runner()
    a = job(list(range(9000)))
    b = job(a.ids)
    r._prefix_producers = [(a, [8192])]
    before = engagement.snapshot().get("apc_prefix_wait", {}).get("count", 0)
    assert r._prefix_wait(b) and r._prefix_wait(b)
    assert engagement.snapshot()["apc_prefix_wait"]["count"] == before + 1


def test_no_wait_behind_another_namespace_or_background_work():
    r = runner()
    ids = list(range(3000))
    a, b = job(ids), job(ids)
    r._prefix_producers = [(a, [2048])]
    assert r._prefix_wait(b)
    b = job(ids)
    b.adapter = "lora-x"
    assert not r._prefix_wait(b)
    a.priority = -1
    assert not r._prefix_wait(job(ids))
    # a follower that drafts differently reads another cache namespace
    a.priority = 0
    a.apc_salt = 11
    drv = SimpleNamespace(
        will_draft=lambda **kw: kw["draft"], apc_salt=lambda e, d, n: 11 if d else 12
    )
    for follower, drafts, waits in ((job(ids), True, True), (job(ids), False, False)):
        follower.driver, follower.allow_draft = drv, drafts
        assert r._prefix_wait(follower) is waits


def follower(ids, n=8192, *, leader=None, cached=0, ready=None):
    """A runner with one leader that plans a checkpoint at ``n``, and a follower of the same prompt."""
    r = runner()
    a, b = job(leader if leader is not None else ids), job(ids)
    a.stats.cached_tokens = cached
    if ready is not None:
        r.apc_manager.checkpoint_ready = lambda keys, salt: len(keys) in ready
    r._prefix_producers = [(a, [n])]
    return r, a, b


def test_what_is_already_cached_is_not_a_reason_to_wait():
    ids = list(range(64000))
    r, _a, b = follower(
        ids, 64000 - 8, leader=ids + list(range(90000)), cached=60000
    )  # 94,000 tokens of the leader's own, to save 4,000
    assert not r._prefix_wait(b)


def test_a_request_that_never_reads_the_cache_does_not_wait():
    ids = list(range(9000))
    for change in (
        {"prompt_logprobs": 0},
        {"cache_plan": {"writes": [], "points": []}},
        {"speech_tap": SimpleNamespace(needs_full_prefill=True)},
    ):
        r, _a, b = follower(ids)
        for k, v in change.items():
            setattr(b, k, v)
        assert not r._prefix_wait(b), change


def test_background_rows_read_the_cache_and_wait_for_each_other_only():
    """Background work uses the prefix cache; its leader is paused while an interactive request waits, so that one never
    stands behind it."""
    for leader, waiter, waits in ((-1, -1, True), (0, -1, True), (-1, 0, False)):
        r, a, b = follower(list(range(9000)))
        a.priority, b.priority = leader, waiter
        assert r._prefix_wait(b) is waits, (leader, waiter)


def test_a_reference_checkpoint_is_waited_for_until_the_join_and_never_to_the_end():
    ids = list(range(9000))
    mode, pending = ["join"], ["join"]
    r, a, b = follower(ids)
    a.driver = SimpleNamespace(
        planned_checkpoints=None,
        will_draft=lambda **kw: False,
        apc_salt=lambda e, d, n: None,
        late_publication=lambda h, n: mode[0],
        reference_pending=lambda h, n: pending[0],
    )
    a.apc_salt = None
    assert r._prefix_wait(b)
    a.stats.t_first = 1.0
    assert r._prefix_wait(b)  # published at the leader's next step, not yet
    late = job(ids)
    late.driver = None
    assert r._prefix_wait(late)  # an arrival between first token and join
    pending[0] = None
    assert not r._prefix_wait(b)
    mode[0] = "end"
    a.stats.t_first = 0.0
    assert not r._prefix_wait(job(ids))


def test_a_wait_goes_on_while_the_leader_moves_and_ends_when_it_stands_still(
    monkeypatch,
):
    from yunshu_engine import batch_runner

    now = [100.0]
    monkeypatch.setattr(batch_runner.time, "monotonic", lambda: now[0])
    ids = list(range(9000))
    r, a, b = follower(ids, ready=[])
    assert r._prefix_wait(b)
    for _ in range(100):  # 900 s of a slow leader
        now[0] += 9.0
        a.stats.prefill_done += 64
        assert r._prefix_wait(b)
    now[0] += 14.9
    assert r._prefix_wait(b)
    now[0] += 0.2
    assert not r._prefix_wait(b)
    c = job(ids)
    r._prefix_producers = [(c, [8192])]  # a new leader
    assert not r._prefix_wait(b)


def test_a_dead_producer_hands_over_and_a_published_point_releases_for_good():
    ids = list(range(20000))
    ready: list = []
    r, a, b = follower(ids, ready=ready)
    a.stats.prefill_done = 8000
    assert r._prefix_wait(b)
    a.abandoned = True
    second = job(ids)
    second.stats.prefill_done = 8000
    r._prefix_producers = [(second, [8192])]
    assert r._prefix_wait(b)
    third = job(ids)
    r._prefix_producers = [(third, [16384])]  # a longer one: not waited for
    second.stats.t_first = 1.0
    assert not r._prefix_wait(b)
    assert not r._prefix_wait(b)
