"""Orphan adoption: a vanished client's generation is kept and adopted by an identical retry."""

import asyncio
import threading
from types import SimpleNamespace

from tests.support.orphan_adoption_support import FakeEngine, _take  # noqa: F401,F811
from yunshu_engine import orphan_adoption as oa
from yunshu_engine.request import RequestOutput
from yunshu_engine.serving.work_scheduler import WorkClass


def _run(coro):
    return asyncio.run(coro)


def test_retry_adopts_orphan_and_work_is_not_repeated():
    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=30)
        c1 = threading.Event()
        it = oa.run("k", eng.start, c1, 5.0, 2, reg)
        got = await _take(it, 5)
        c1.set()  # client timeout: disconnect
        await it.aclose()
        assert len(reg.snapshot()) == 1  # parked, not cancelled
        assert not eng.cancels[0].is_set()
        await asyncio.sleep(0.1)  # keeps decoding in the background
        c2 = threading.Event()
        t0 = asyncio.get_running_loop().time()
        outs = [o async for o in oa.run("k", eng.start, c2, 5.0, 2, reg)]
        assert eng.starts == 1
        assert eng.produced == 30
        text = "".join(o.new_text for o in outs)
        assert text == "".join(f"t{i} " for i in range(30))
        assert text.startswith("".join(o.new_text for o in got))
        assert outs[-1].finish_reason == "stop"
        assert reg.adopted_total == 1 and reg.snapshot() == []
        assert asyncio.get_running_loop().time() - t0 < 4.0  # the grace is 5 s

    _run(main())


def test_unadopted_orphan_is_cancelled_at_window_end():
    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=500, tick=0.01)
        c1 = threading.Event()
        it = oa.run("k", eng.start, c1, 0.2, 2, reg)
        await _take(it, 2)
        c1.set()
        await it.aclose()
        await asyncio.sleep(0.5)
        assert eng.cancels[0].is_set()
        assert reg.expired_total == 1 and reg.snapshot() == []
        assert eng.produced < 100

    _run(main())


def test_explicit_cancel_stops_at_once():
    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=500)
        c1 = threading.Event()
        it = oa.run("k", eng.start, c1, 60.0, 2, reg)
        await _take(it, 2)
        c1.explicit_cancel = True
        c1.set()
        await it.aclose()
        assert eng.cancels[0].is_set() and reg.snapshot() == []

    _run(main())


def test_two_live_identical_requests_are_not_merged():
    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=10)
        a = oa.run("k", eng.start, threading.Event(), 5.0, 2, reg)
        b = oa.run("k", eng.start, threading.Event(), 5.0, 2, reg)
        ra, rb = await asyncio.gather(_take(a, 99), _take(b, 99))
        assert eng.starts == 2 and len(ra) == len(rb) == 10

    _run(main())


def test_different_key_does_not_adopt():
    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=50)
        c1 = threading.Event()
        it = oa.run("k1", eng.start, c1, 5.0, 2, reg)
        await _take(it, 2)
        c1.set()
        await it.aclose()
        await _take(oa.run("k2", eng.start, threading.Event(), 5.0, 2, reg), 1)
        assert eng.starts == 2
        reg.cancel_all()

    _run(main())


def test_orphan_limit_evicts_oldest_and_zero_grace_cancels():
    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=500)
        for k in ("a", "b", "c"):
            c = threading.Event()
            it = oa.run(k, eng.start, c, 60.0, 2, reg)
            await _take(it, 1)
            c.set()
            await it.aclose()
        assert len(reg.snapshot()) == 2 and eng.cancels[0].is_set()
        c = threading.Event()
        it = oa.run("z", eng.start, c, 0.0, 2, reg)
        await _take(it, 1)
        c.set()
        await it.aclose()
        assert eng.cancels[-1].is_set()
        reg.cancel_all()

    _run(main())


def test_finished_orphan_replays_after_original_ended():
    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=5)
        c1 = threading.Event()
        it = oa.run("k", eng.start, c1, 5.0, 2, reg)
        await _take(it, 1)
        c1.set()
        await it.aclose()
        await asyncio.sleep(0.3)  # generation ended while orphaned
        outs = [o async for o in oa.run("k", eng.start, threading.Event(), 5.0, 2, reg)]
        assert eng.starts == 1 and len(outs) == 5

    _run(main())


def test_request_key_ignores_volatile_and_separates_params():
    k1 = oa.request_key(
        "m",
        [{"role": "user", "content": "hi"}],
        {"temperature": 0.7, "timeout_seconds": 5, "cancel_event": object()},
    )
    k2 = oa.request_key(
        "m", [{"role": "user", "content": "hi"}], {"temperature": 0.7, "user": "u"}
    )
    k3 = oa.request_key("m", [{"role": "user", "content": "hi"}], {"temperature": 0.8})
    k4 = oa.request_key(
        "m",
        [{"role": "user", "content": "hi"}],
        {"temperature": 0.7, "tools": [{"a": 1}]},
    )
    assert k1 == k2 and k1 != k3 and k1 != k4
    assert oa.request_key("m", [], {"x": lambda: 1}) is None


def test_tracker_marks_explicit_cancel():
    from yunshu_engine.request_tracker import RequestTracker

    t = RequestTracker()
    g = t.register("r1", "m")
    assert not oa.explicitly_cancelled(g.cancel_event)
    t.cancel("r1")
    assert oa.explicitly_cancelled(g.cancel_event) and g.cancel_event.is_set()
    _ = SimpleNamespace


def test_adopter_gets_rebased_stats_so_replay_is_no_speed():
    from dataclasses import dataclass

    @dataclass
    class Stats:
        t_submit: float = 1.0
        t_admit: float = 1.0
        t_first: float = 2.0
        t_last: float = 50.0
        generated: int = 0
        prefill_done: int = 0
        prefill_total: int = 5
        finish_reason: str | None = None

    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=12)
        orig = Stats(generated=999)

        def start(real_cancel):
            real_cancel.run_stats = orig
            return eng.start(real_cancel)

        c1 = threading.Event()
        it = oa.run("k", start, c1, 5.0, 2, reg)
        await _take(it, 4)
        c1.set()
        await it.aclose()
        await asyncio.sleep(0.05)
        c2 = threading.Event()
        outs = []
        async for o in oa.run("k", start, c2, 5.0, 2, reg):
            outs.append(o)
        mine = c2.run_stats
        assert mine is not orig
        assert mine.replayed >= 4 and mine.generated == 12 - mine.replayed
        assert mine.t_first > orig.t_last and mine.finish_reason == "stop"

    _run(main())


def test_a_server_made_seed_keeps_its_mark_on_the_way_to_the_engine():
    """A client that sends its request again after a broken connection finds the running reply by the request without this seed."""
    from yunshu_engine.request import SamplingParams
    from yunshu_gateway.request_common import fold_seed
    from yunshu_gateway.routers._chat_shared import per_choice_seed

    made = per_choice_seed(None, 0)
    assert isinstance(fold_seed(made), oa.AutoSeed)
    assert isinstance(SamplingParams(seed=made).seed, oa.AutoSeed)


def test_server_made_seed_is_not_identity():
    from yunshu_gateway.routers._chat_shared import per_choice_seed

    m = [{"role": "user", "content": "x"}]
    a = oa.request_key("m", m, {"seed": None, "temperature": 0.7})
    b = oa.request_key("m", m, {"seed": per_choice_seed(None, 0), "temperature": 0.7})
    c = oa.request_key("m", m, {"seed": per_choice_seed(None, 0), "temperature": 0.7})
    assert a == b == c
    assert a != oa.request_key("m", m, {"seed": 5, "temperature": 0.7})
    assert per_choice_seed(7, 0) == 7


def test_omitted_defaults_match_spelled_out_defaults():
    m = [{"role": "user", "content": "x"}]
    a = oa.request_key(
        "m", m, {"max_tokens": 10, "temperature": 0.7, "stop": [], "logprobs": False}
    )
    b = oa.request_key("m", m, {"max_tokens": 10, "top_p": 1.0, "seed": None})
    assert a == b
    assert a != oa.request_key("m", m, {"max_tokens": 10, "temperature": 0.0})


def test_deliberate_break_without_disconnect_cancels_at_once():
    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=500)
        c1 = threading.Event()
        it = oa.run("k", eng.start, c1, 60.0, 2, reg)
        await _take(it, 2)
        await it.aclose()  # the caller just stopped reading; no disconnect signalled
        assert eng.cancels[0].is_set() and reg.snapshot() == [] and c1.is_set()

    _run(main())


def test_run_stats_reach_the_request_before_its_first_token():
    """The console reads the request's phase from RunStats on its cancel event. The runner attaches
    them at admission; they must be visible while the request is still prefilling, not only once
    the first token has been yielded (queued straight to decode, prefill never shown)."""

    class Slow:
        async def gen(self, real_cancel):
            real_cancel.run_stats = object()  # the runner admits the request
            await asyncio.sleep(0.6)  # ...and prefills for a while
            yield RequestOutput(
                request_id="r",
                new_text="a",
                completion_tokens=1,
                finished=True,
                finish_reason="stop",
            )

        def start(self, real_cancel):
            return self.gen(real_cancel)

    async def main():
        eng = Slow()
        caller = threading.Event()
        reg = oa.OrphanRegistry()
        it = oa.run("k", eng.start, caller, 5.0, 2, reg)
        task = asyncio.ensure_future(_take(it, 1))
        await asyncio.sleep(0.3)
        assert not task.done()
        assert getattr(caller, "run_stats", None) is not None
        await task

    _run(main())


def test_the_generation_inherits_the_request_s_cache_store_opt_out():
    """X-Yunshu-Cache-Store: off lives on the caller's cancel event; the engine is handed the
    linked event, so it must carry it (the VLM path stored the prompt of an opted-out request)."""

    async def main():
        eng = FakeEngine(n=2)
        caller = threading.Event()
        caller.cache_store = False
        caller.work = WorkClass(-1)
        await _take(oa.run("k", eng.start, caller, 5.0, 2, oa.OrphanRegistry()), 2)
        real = eng.cancels[0]
        assert real.cache_store is False and real.work is caller.work
        plain = threading.Event()  # no attribute: the engines default to storing
        eng2 = FakeEngine(n=1)
        await _take(oa.run("k2", eng2.start, plain, 5.0, 2, oa.OrphanRegistry()), 1)
        assert getattr(eng2.cancels[0], "cache_store", True) is True

    _run(main())


def test_a_dropped_non_stream_request_is_parked_too():
    """The gateway's disconnect guard sets the event, then cancels the task that folds (B-075)."""
    from yunshu_gateway import streaming

    async def main():
        reg = oa.OrphanRegistry()
        eng = FakeEngine(n=30)
        cancel = threading.Event()

        async def fold():
            return [o async for o in oa.run("k", eng.start, cancel, 5.0, 2, reg)]

        async def gone(request):
            return eng.produced >= 3

        streaming.client_disconnected, real = gone, streaming.client_disconnected
        try:
            done = await streaming.run_with_disconnect_guard(
                object(), fold(), poll_interval=0.01, cancel_event=cancel
            )
        finally:
            streaming.client_disconnected = real
        assert done is None and len(reg.snapshot()) == 1
        again = [
            o async for o in oa.run("k", eng.start, threading.Event(), 5.0, 2, reg)
        ]
        assert eng.starts == 1 and again[-1].finish_reason == "stop"

    _run(main())
