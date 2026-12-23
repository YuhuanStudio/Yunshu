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
    assert r._prefix_wait(b)  # asked a moment ago
    r.PUBLISHED_POLL_S = 0.0
    assert not r._prefix_wait(b)


def test_wait_is_taken_only_while_the_producer_is_within_twice_the_shared_prefix():
    r = runner()
    a = job(list(range(40000)))
    b = job(list(range(9000)) + [99999])  # shares 9000 tokens, checkpoint at 8192
    r._prefix_producers = [(a, [8192])]
    assert not r._prefix_wait(b)  # 40000 to go: prefill the 8192 now
    a.stats.prefill_done = 40000 - 2 * 8192
    assert r._prefix_wait(b)
    a.stats.cached_tokens, a.stats.prefill_done = 4096, 40000 - 2 * 8192 - 4096
    assert r._prefix_wait(b)
    a.stats.prefill_done -= 1
    assert not r._prefix_wait(b)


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
    b.adapter = "lora-x"
    assert not r._prefix_wait(b)
    b.adapter = None
    a.priority = -1
    assert not r._prefix_wait(b)
    b.priority = -1
    assert r._prefix_wait(b)
    # a follower that drafts differently reads another cache namespace
    a.priority = b.priority = 0
    a.apc_salt = 11
    drv = SimpleNamespace(
        will_draft=lambda **kw: kw["draft"], apc_salt=lambda e, d, n: 11 if d else 12
    )
    for follower, drafts, waits in ((job(ids), True, True), (job(ids), False, False)):
        follower.driver, follower.allow_draft = drv, drafts
        assert r._prefix_wait(follower) is waits
