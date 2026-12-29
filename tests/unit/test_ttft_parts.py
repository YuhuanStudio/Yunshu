"""SPEC-131: the times a request reports are the times it spent, on one clock, and they add up.

Every number here is scripted on a fake clock, so a stage that stops being charged shows up as a
part that does not add up rather than as a slower machine.
"""

from __future__ import annotations

import re
import time

import pytest

from yunshu_engine import fn_ttft

NUM = re.compile(r"(\w+)=(-?[\d.]+)")


class Clock:
    """A clock that only moves when a test says so."""

    def __init__(self, start: float = 1000.0) -> None:
        self.t = start

    def __call__(self) -> float:
        return self.t

    def step(self, dt: float) -> float:
        self.t += dt
        return self.t


def numbers(line: str) -> dict[str, float]:
    """Every ``name=value`` of an fn_ttft line, the brackets' parts included."""
    return {k: float(v) for k, v in NUM.findall(line)}


def test_the_submit_parts_tile_the_span(monkeypatch):
    """The driver's own order for one prefill step, then the eval: nothing left in ``other``."""
    clock = Clock()
    monkeypatch.setattr(fn_ttft.time, "perf_counter", clock)
    tm = fn_ttft.Timer()  # t0
    clock.step(0.010)  # the tail-checkpoint replay lookup
    tm.mark_part("replay")
    clock.step(0.020)  # reserve_prompt_kv
    tm.mark_part("kv")
    clock.step(0.030)  # the prefetcher's begin
    tm.mark_part("ple")
    clock.step(0.500)  # layer.prefill: the segment's own forward
    tm.mark_part("pre")
    clock.step(0.040)  # the prefetcher's stats and its log line
    tm.mark_part("ple")
    clock.step(0.005)  # the snapshot taps
    tm.mark_part("snap")
    clock.step(0.007)  # what is left of the span
    tm.mark_part("rest")
    clock.step(0.100)  # _draw
    tm.mark("draw")
    clock.step(0.900)  # the eval that returns
    tm.mark("wait")
    got = numbers(tm.line("driver", 100, 0))
    assert got["submit"] == 10 + 20 + 30 + 500 + 40 + 5 + 7
    assert got["ple"] == 30 + 40  # both of its charges, one name
    assert got["pre"] == 500
    assert got["other"] == 0.0, got  # the stages tile the span
    assert got["total"] == 1612.0


def test_the_turns_of_other_rows_are_a_stage_of_their_own(monkeypatch):
    """A row whose prefill comes in two steps: the wait between them is charged, not left in other."""
    clock = Clock()
    monkeypatch.setattr(fn_ttft.time, "perf_counter", clock)
    first = fn_ttft.Timer()  # step one starts at 1000
    clock.step(0.200)
    first.mark("wait")
    clock.step(0.250)  # other rows run while this one waits for its next turn
    second = fn_ttft.Timer()  # step two starts 0.25 s later
    clock.step(0.300)
    second.mark("wait")
    # what the driver does at the merge: the gap before this step belongs to no stage yet
    assert first.note_gap(second.t0) == 0.25
    assert second.note_gap(first.last) == 0.0  # never backwards
    first.merge(second)
    got = numbers(first.line("driver", 100, 0))
    assert got["stand"] == 250.0
    assert got["other"] == 0.0, got


def test_the_driver_charges_every_part_of_submit(monkeypatch):
    """A part nobody marks would silently vanish from ``submit``: a real prefill on the CPU marks them all."""
    pytest.importorskip("mlx.core")
    from tests.support.round_driver_dense_support import make, mx, tiny_dense
    from tests.support.round_driver_textlm_support import prompt, request

    parts, stages, gaps = set(), set(), []
    real = fn_ttft.Timer

    class Spy(real):
        def mark_part(self, name):
            parts.add(name)
            super().mark_part(name)

        def mark(self, stage):
            stages.add(stage)
            super().mark(stage)

        def note_gap(self, began):
            gaps.append(super().note_gap(began))
            return gaps[-1]

    monkeypatch.setattr(fn_ttft, "Timer", Spy)
    before = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        adapter = tiny_dense()
        d = make(adapter, True)
        d.add(request(adapter, prompt(20), n=40))
        for _ in range(3):
            d.step()
        # beside a decoding row a prompt is read in steps of ``chunk`` tokens
        d.add(request(adapter, prompt(200), n=2))
        for _ in range(60):
            d.step()
    finally:
        mx.set_default_device(before)
    assert parts == set(fn_ttft.SUBMIT_PARTS)
    # ``submit`` is the sum of its parts: marking it too would count the span twice
    assert stages <= set(fn_ttft.STAGES)
    # and the turns of other rows are charged from the row timer, not left in ``other``
    assert gaps, "no row was prefilled in more than one step: the test proves nothing"


def test_a_line_keeps_its_shape(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(fn_ttft.time, "perf_counter", clock)
    tm = fn_ttft.Timer()
    clock.step(0.01)
    tm.mark_part("pre")
    clock.step(0.02)
    tm.mark("wait")
    line = tm.line("lane", 7, 3)
    assert re.match(
        r"fn_ttft path=lane ids=7 hit=3 segs=0 \| submit=[\d.]+ "
        r"\w+=[\d.]+(?: \w+=[\d.]+)* \(submit: \w+=[\d.]+(?: \w+=[\d.]+)*\) "
        r"other=-?[\d.]+ total=[\d.]+ ms$",
        line,
    ), line
    for name in (*fn_ttft.STAGES, "submit", *fn_ttft.SUBMIT_PARTS):
        assert f"{name}=" in line


# ── the served row: the parts of a TTFT ─────────────────────────────────────────────────────────


def _request(clock: float = 5000.0):
    """One request shaped like a served one: 10 ms of gateway, 30 ms of queue, a 300 ms prefix take
    from the SSD tier, 590 ms of prefill of which 180 ms were turns of other rows."""
    from yunshu_engine.batch_runner import RunStats

    st = RunStats()
    st.t_submit = clock + 0.010  # submitted 10 ms after it arrived
    st.t_admit = clock + 0.030
    st.cache_reload_ms = 300.0
    st.t_prefill_start = clock + 0.330  # its own first prefill atom, after the take
    st.t_prefill_end = clock + 0.900
    st.t_first = clock + 0.920
    st.t_last = clock + 1.500
    st.wait_s = 0.180
    return st


def test_the_parts_of_a_ttft_add_up_to_it():
    """gateway + queue + prefill is the whole TTFT; wait, restore and paused are parts inside three."""
    st = _request()
    arrived = st.t_submit - 0.010
    stats = _stats_with(st, arrived)
    ttft = (st.t_first - arrived) * 1000
    parts = sum(stats[k] or 0.0 for k in ("gateway_ms", "queue_wait_ms", "prefill_ms"))
    assert abs(parts - ttft) / ttft < 0.05, (parts, ttft)
    # the three inside parts sit inside the three above, they do not add to the TTFT again
    assert stats["wait_ms"] <= stats["prefill_ms"]
    assert stats["restore_ms"] <= stats["queue_wait_ms"]


def test_a_wait_for_the_mlx_thread_before_the_submit_is_queue_time_once():
    """The request was prepared 8 ms late because the thread was at work: queue time, and no gateway time as well."""
    st = _request()
    arrived = st.t_submit - 0.010
    plain = _stats_with(st, arrived)
    info = _info_with(st, arrived)
    info.latency_marks = {"prepare_queued": 7.000, "template_start": 7.008}
    from yunshu_gateway import x_yunshu

    waited = x_yunshu.build_stats(info)
    assert waited["queue_wait_ms"] - plain["queue_wait_ms"] == pytest.approx(8.0)
    assert plain["gateway_ms"] - waited["gateway_ms"] == pytest.approx(8.0)
    assert waited["ttft_ms"] == plain["ttft_ms"]


def _info_with(st, arrived: float):
    from yunshu_gateway import x_yunshu

    info = x_yunshu.RequestInfo("req_test", "POST", "/v1/chat/completions")
    info.arrived = arrived
    info.gen = type("G", (), {"stats": st})()  # RequestInfo.stats reads gen.stats
    return info


def _stats_with(st, arrived: float) -> dict:
    from yunshu_gateway import x_yunshu

    return x_yunshu.build_stats(_info_with(st, arrived))


def test_a_request_that_waited_out_a_pause_says_so():
    from yunshu_gateway import x_yunshu

    st = _request()
    info = _info_with(
        st, st.t_submit - 185.510
    )  # the gateway held it 185.5 s before submit
    info.scope_state = {"paused_s": 185.5}
    built = x_yunshu.build_stats(info)
    assert built["paused_ms"] == 185500.0
    assert built["gateway_ms"] == 185510.0
    assert built["paused_ms"] <= built["gateway_ms"]


def test_a_request_that_was_never_paused_reports_no_pause():
    st = _request()
    built = _stats_with(st, st.t_submit - 0.010)
    assert built["paused_ms"] is None
    assert built["wait_ms"] == 180.0
    assert built["restore_ms"] == 300.0
    assert built["gateway_ms"] == 10.0
    assert built["queue_wait_ms"] == 320.0
    assert built["prefill_ms"] == 590.0


def test_the_served_row_carries_the_new_fields():
    from yunshu_gateway import serve_log

    st = _request()
    row = serve_log.event_from_stats(_stats_with(st, st.t_submit - 0.010), {})
    for key in (
        "gateway_ms",
        "wait_ms",
        "restore_ms",
        "paused_ms",
        "queue_wait_ms",
        "ttft_ms",
    ):
        assert key in row, key


# ── one clock for one request ───────────────────────────────────────────────────────────────────


def test_an_adopted_orphan_reports_no_negative_queue_wait():
    """The adopter's copy must carry the adopter's clock everywhere: ``t_prefill_start`` was the
    one left behind, and ``prefill_began`` prefers it (two served rows on 12-26 read -4587 ms)."""
    from yunshu_engine import orphan_adoption
    from yunshu_engine.batch_runner import RunStats
    from yunshu_gateway import x_yunshu

    orig = RunStats()
    now = 9000.0
    orig.t_submit = now - 5.0  # the orphan was submitted 5 s ago
    orig.t_admit = now - 4.9
    orig.t_prefill_start = now - 4.5872  # and began prefilling 4.587 s ago
    orig.t_prefill_end = now - 4.0
    orig.t_first = now - 0.5
    orig.t_last = now - 0.1
    orig.prefill_total = orig.prefill_done = 100

    class _Cancel:
        run_stats = orig

    cancel = _Cancel()
    orphan_adoption._publish_stats(
        gen=_Gen(cancel), caller_cancel=cancel, out=_Out(10), replay_n=4
    )
    mine = cancel.run_stats
    assert mine is not orig and mine.replayed == 4
    began = x_yunshu.prefill_began(mine)
    assert began >= mine.t_submit, (began, mine.t_submit)
    built = _stats_with(mine, mine.t_submit - 0.001)
    assert (built["queue_wait_ms"] or 0.0) >= 0.0, built["queue_wait_ms"]


class _Gen:
    def __init__(self, cancel):
        self.real_cancel = cancel


class _Out:
    def __init__(self, done):
        self.completion_tokens = done
        self.finished = True
        self.finish_reason = "stop"


class _PauseMgr:
    """A manager whose pause ends after ``reads`` looks at it."""

    def __init__(self, reads: int = 3):
        self.waiting_requests = 0
        self._reads = 0
        self._left = reads

    @property
    def paused(self):
        self._reads += 1
        if self._left <= 0:
            return None
        self._left -= 1
        return {"reason": "window", "retry_after_s": 5, "wait_s": 30}


class _App:
    def __init__(self, mgr):
        from yunshu_gateway import guards

        self.state = type("S", (), {"server_state": guards.ServerState.RUNNING})()
        self.state.registry = type("R", (), {"model_manager": mgr})()


@pytest.mark.asyncio
async def test_a_request_held_by_a_pause_records_how_long():
    from yunshu_gateway import guards

    mgr = _PauseMgr()
    scope = {"state": {}}
    refused = await guards._wait_out_pause(_App(mgr), False, scope)
    assert refused is None  # the pause ended, so the request goes on
    assert scope["state"]["paused_s"] > 0.0
    assert mgr.waiting_requests == 0


@pytest.mark.asyncio
async def test_a_background_request_held_to_the_end_of_a_pause_says_so_too():
    from yunshu_gateway import guards

    mgr = _PauseMgr(reads=2)
    scope = {}  # no state yet: the guard creates it
    refused = await guards._wait_out_pause(_App(mgr), True, scope)
    assert refused is None
    assert scope["state"]["paused_s"] > 0.0


def test_no_timestamp_of_an_adopted_request_is_older_than_the_adoption():
    """The invariant behind the fix, stated so a field added later cannot slip past it: a rebased
    copy holds no timestamp from the orphan's clock."""
    from yunshu_engine import orphan_adoption
    from yunshu_engine.batch_runner import RunStats

    # the clock itself: a fixed number is "later" than now on a machine started less than that many seconds ago
    now = time.perf_counter()
    orig = RunStats()
    stamps = [n for n in orig.__dataclass_fields__ if n.startswith("t_")]
    assert len(stamps) >= 6, stamps  # a new timestamp field has to be rebased too
    for name in stamps:
        setattr(orig, name, now - 10.0)
    orig.prefill_total = orig.prefill_done = 100

    class _Cancel:
        run_stats = orig

    cancel = _Cancel()
    orphan_adoption._publish_stats(
        gen=_Gen(cancel), caller_cancel=cancel, out=_Out(10), replay_n=4
    )
    late = {
        name: getattr(cancel.run_stats, name)
        for name in stamps
        if getattr(cancel.run_stats, name) < now - 1e-9
    }
    assert not late, late


# ── why a store said no, and a request whose client left ────────────────────────────────────────


def _apc():
    from yunshu_engine.apc_manager import YunshuAPCManager

    return YunshuAPCManager(
        num_blocks=64,
        block_size=16,
        overrides={"memory_max_gb": 4, "checkpoint_interval_tokens": 0},
        head_marker=None,
        prefill_alignment=64,
    )


def test_a_store_that_said_no_says_why():
    """SPEC-131 item 6: the log said ``ok=False`` for 336064, 355264 and 357184 tokens."""
    m = _apc()
    before = m._store_counters()
    m.exact_cache_min_tokens = 1000
    assert "store minimum" in m._store_refusal(512, before)
    m.exact_cache_min_tokens = 16
    m._exact_cache_max = 0
    m.disk = None
    assert m._store_refusal(512, before) == "no tier to store in"
    m._exact_cache_max = 1
    assert m._store_refusal(0, before) == "empty"
    m.stats.memory_skips += 1  # the store could not keep it and there is no disk
    assert m._store_refusal(512, before) == "no room in the memory budget"
    m.stats.rejects += 1  # the upstream recorded an unclonable prompt cache
    assert "cloned" in m._store_refusal(512, before)


@pytest.mark.asyncio
async def test_a_request_whose_client_left_is_not_held_to_the_end_of_the_pause():
    """SPEC-131 item 7: one request waited 2877 s through pauses and was then answered 503."""
    import asyncio

    from yunshu_gateway import guards
    from yunshu_gateway.middleware.disconnect import SCOPE_KEY

    mgr = _PauseMgr(reads=1000)  # the pause never ends on its own
    gone = asyncio.Event()
    gone.set()
    scope = {"state": {}, SCOPE_KEY: gone}
    assert await guards._wait_out_pause(_App(mgr), False, scope) is guards.CLIENT_GONE
    assert mgr.waiting_requests == 0
    # and it is logged as a request whose client left, not as a server error
    from yunshu_gateway import serve_log

    assert serve_log.event_from_stats({}, {"status": 499})["status"] == 499


@pytest.mark.asyncio
async def test_a_gone_client_is_answered_499_and_not_held_to_the_end_of_the_pause():
    """The other half of item 7: the guard ends it instead of answering a 503 nobody reads."""
    import asyncio

    from yunshu_gateway import guards
    from yunshu_gateway.middleware.disconnect import SCOPE_KEY

    mgr = _PauseMgr(reads=1000)  # the pause never ends on its own
    gone = asyncio.Event()
    gone.set()
    scope = {
        "type": "http",
        "app": _App(mgr),
        "path": "/v1/chat/completions",
        "method": "POST",
        "headers": [],
        "state": {},
        SCOPE_KEY: gone,
    }
    sent = []

    async def send(message):
        sent.append(message)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    await guards.GatewayGuardsMiddleware._gated(
        None, scope, receive, send, "/v1/chat/completions"
    )
    assert sent and sent[0]["type"] == "http.response.start"
    assert sent[0]["status"] == 499, sent[0]
    assert mgr.waiting_requests == 0


def test_a_request_whose_client_left_is_logged_at_info(caplog):
    """SPEC-131 item 7: 503 >= 500 made a client that hung up read as a server error."""
    import logging

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse
    from fastapi.testclient import TestClient

    from yunshu_gateway.middleware.request_logging import RequestLoggingMiddleware

    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def chat():
        return JSONResponse(status_code=499, content={"error": {"message": "gone"}})

    app.add_middleware(RequestLoggingMiddleware)
    with caplog.at_level(logging.INFO, logger="yunshu.gateway"):
        r = TestClient(app).post("/v1/chat/completions", json={})
    assert r.status_code == 499
    # ours only: with INFO on, the test client (httpx) logs the answer too
    rows = [
        r_
        for r_ in caplog.records
        if r_.name.startswith("yunshu") and " 499 " in r_.getMessage()
    ]
    assert rows, [r_.getMessage() for r_ in caplog.records]
    assert [r_.levelname for r_ in rows] == ["INFO"], [r_.levelname for r_ in rows]
