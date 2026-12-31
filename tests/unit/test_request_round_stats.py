"""One HTTP reply may finish after a tool round that produced no token."""

import pytest

from yunshu_engine.batch_runner import RunStats
from yunshu_engine.request_tracker import RequestTracker, current_request_info
from yunshu_gateway.x_yunshu import RequestInfo, build_stats, phase_offsets_ms


def linked(info, tracker, name, stats):
    token = current_request_info.set(info)
    try:
        gen = tracker.register(name, "m")
        gen.cancel_event.run_stats = stats
        return gen
    finally:
        current_request_info.reset(token)


def round_at(start, generated=11):
    return RunStats(
        prompt_tokens=100,
        t_submit=start,
        t_admit=start + 0.1,
        t_first=start + 0.5,
        t_last=start + 1.5,
        generated=generated,
    )


@pytest.mark.parametrize("cancelled", [False, True])
@pytest.mark.parametrize("previous", [1, 2])
def test_tokenless_last_round_keeps_the_reply_timings(cancelled, previous):
    info = RequestInfo("r", "POST", "/v1/responses", arrived=100, t_done=110)
    tracker = RequestTracker()
    for i in range(previous):
        linked(info, tracker, str(i), round_at(101 + i * 2))
    last = linked(info, tracker, "empty", RunStats(t_submit=109))
    last.cancelled = cancelled
    stats = build_stats(info, {"completion_tokens": 11 * previous})
    assert stats["ttft_ms"] == 1500
    assert stats["decode_tps"] == 10
    assert stats["prefill_ms"] == 400 * previous
    offsets = phase_offsets_ms(info)
    assert offsets["first_token"] == 1500
    assert offsets["last_token"] == 2500 + 2000 * (previous - 1)
    assert offsets["admit"] == 1100
    assert stats.get("cancelled", False) is cancelled


def test_choices_are_counted_once_and_hidden_compaction_is_separate():
    info = RequestInfo("r", "POST", "/v1/chat/completions", arrived=100)
    tracker = RequestTracker()
    shared = round_at(101)
    linked(info, tracker, "a", shared)
    linked(info, tracker, "alias", shared)
    linked(info, tracker, "b", round_at(103))
    info.hidden = RequestInfo("summary", "POST", "/internal", arrived=100)
    linked(info.hidden, tracker, "hidden", round_at(100))
    assert len(info.rounds) == 2
    assert build_stats(info, {"completion_tokens": 22})["decode_tps"] == 10


def test_a_request_with_no_tokens_has_no_token_offsets():
    info = RequestInfo("r", "POST", "/v1/responses", arrived=100, t_done=101)
    linked(info, RequestTracker(), "empty", RunStats(t_submit=100.5))
    stats = build_stats(info)
    assert stats["ttft_ms"] is None
    assert stats["decode_tps"] is None
    assert phase_offsets_ms(info)["last_token"] is None


def test_adopted_round_does_not_subtract_replayed_tokens_twice(monkeypatch):
    from types import SimpleNamespace

    from yunshu_engine import orphan_adoption

    info = RequestInfo("r", "POST", "/v1/responses", arrived=100, t_done=110)
    tracker = RequestTracker()
    linked(info, tracker, "first", round_at(101))
    adopted = linked(info, tracker, "adopted", RunStats())
    del adopted.cancel_event.run_stats
    source = SimpleNamespace(real_cancel=SimpleNamespace(run_stats=round_at(90)))
    clock = iter([104, 105])
    monkeypatch.setattr(orphan_adoption.time, "perf_counter", lambda: next(clock))
    orphan_adoption._publish_stats(
        source, adopted.cancel_event, SimpleNamespace(completion_tokens=7), 7
    )
    orphan_adoption._publish_stats(
        source, adopted.cancel_event, SimpleNamespace(completion_tokens=11), 7
    )
    monkeypatch.undo()
    assert adopted.stats.generated == 4
    assert build_stats(info, {"completion_tokens": 22})["decode_tps"] == 6.5


def test_reading_rounds_during_registration_and_release_at_request_end():
    import concurrent.futures
    import gc
    import threading
    import weakref

    tracker = RequestTracker()
    info = RequestInfo("r", "POST", "/v1/responses")
    finished = threading.Event()
    refs = []

    def read(record):
        while not finished.is_set():
            rounds = record.rounds
            assert len({id(st) for st in rounds}) == len(rounds)

    with concurrent.futures.ThreadPoolExecutor(1) as pool:
        reader = pool.submit(read, info)
        try:
            for i in range(100):
                gen = linked(info, tracker, str(i), round_at(100 + i * 2))
                refs.append(weakref.ref(gen))
                tracker.unregister(str(i))
            assert len(info.rounds) == 100
        finally:
            finished.set()
            reader.result(timeout=5)
    del gen, info
    gc.collect()
    assert not any(ref() is not None for ref in refs)
