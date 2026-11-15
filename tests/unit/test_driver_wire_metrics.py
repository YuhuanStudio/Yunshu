"""Rows 37, 38, 43, 69, 70: the round driver feeds the same live counters the fast path fed.

Fakes only: the runner is built with ``__new__`` and its driver is a list of scripted steps.
"""

from __future__ import annotations

import contextlib
import time
from types import SimpleNamespace

from yunshu_engine import server_metrics
from yunshu_engine.vlm_batch_runner import RunStats, VLMBatchRunner
from yunshu_engine.vlm_engine import VLMEngine


class _Driver:
    def __init__(self, steps):
        self._steps = list(steps)
        self.rows = []
        self.can_draft = False

    def step(self):
        return self._steps.pop(0)

    def flush_checkpoints(self):
        pass


class _Meter:
    def span(self):
        return contextlib.nullcontext()


def _runner(tokens):
    job = SimpleNamespace(
        ids=[1, 2, 3],
        stats=RunStats(prefill_total=3, cached_tokens=0),
        start=time.perf_counter(),
        abandoned=False,
        cancel_event=None,
        processors=[],
        guide=None,
        driver=None,
        terminal=False,
    )
    r = VLMBatchRunner.__new__(VLMBatchRunner)
    r.driver = _Driver([[_token(job, t)] for t in tokens])
    r._aux_driver = None
    r.drafter = None
    r.driver_busy_meter = _Meter()
    r._driver_jobs = {id(job): job}
    r._vocab_owner = None
    r.apc_manager = None
    emitted = []
    r._emit = lambda j, item: emitted.append(item)
    return r, job, emitted


def _token(job, value):
    return SimpleNamespace(
        handle=job, token=value, logprob=None, finish=None, prompt_logprobs=None
    )


def test_each_inter_token_gap_reaches_server_metrics(monkeypatch):
    gaps = []
    fake = SimpleNamespace(record_itl=gaps.append)
    monkeypatch.setattr(server_metrics, "get_server_metrics", lambda: fake)
    r, job, emitted = _runner([5, 6, 7])
    for _ in range(3):
        r._step_driver(primary=True)
    # the first token has no gap; the two later tokens each record one
    assert len(gaps) == 2 and all(g > 0 for g in gaps)
    # the same pass keeps the per-request timings the x_yunshu stats read (row 70)
    assert job.stats.generated == 3
    assert 0 < job.stats.t_first <= job.stats.t_last
    assert emitted[-3:] == [(5, None), (6, None), (7, None)]


def test_first_token_counts_a_prefix_cache_hit_or_miss(monkeypatch):
    counted = []

    class _Prom:
        def inc_counter(self, name, labels=None, amount=1):
            counted.append((name, labels))

    from yunshu_gateway.middleware import prometheus_exporter

    monkeypatch.setattr(prometheus_exporter, "get_prometheus_metrics", lambda: _Prom())
    engine = SimpleNamespace(model_name="m1")
    VLMEngine._count_prefix_cache(engine, 12)
    VLMEngine._count_prefix_cache(engine, 0)
    assert counted == [
        ("kv_prefix_cache_hits", {"model_id": "m1"}),
        ("kv_prefix_cache_misses", {"model_id": "m1"}),
    ]


def test_first_token_records_the_cache_tier_for_x_yunshu(monkeypatch):
    # row 43: already served by the driver's _note_cache; pinned so it stays so
    r = VLMBatchRunner.__new__(VLMBatchRunner)
    r.apc_manager = SimpleNamespace(
        take_lookup=lambda n, cached, since=None: SimpleNamespace(
            cached=True,
            tier="ram",
            ms=1.5,
            device=None,
            t=time.perf_counter(),
            prompt_len=10,
        )
    )
    job = SimpleNamespace(ids=[0] * 10, stats=RunStats(cached_tokens=6, t_admit=1.0))
    r._note_cache(job)
    assert job.stats.cache_tier == "ram"
    assert job.stats.cache_reason == "hit"


def test_driver_prefill_progress_lands_on_the_request_stats():
    # row 69: the live prefill progress comes from RunStats (x_yunshu); pinned
    r = VLMBatchRunner.__new__(VLMBatchRunner)
    stats = RunStats(prefill_total=10)
    row = SimpleNamespace(
        done=4, hit=0, req=SimpleNamespace(handle=SimpleNamespace(stats=stats))
    )
    r._note_driver_prefill(SimpleNamespace(rows=[row]))
    assert stats.prefill_done == 4


def test_an_in_flight_request_counts_as_active_for_the_model_manager():
    # row 73: the VLM path already reports in-flight work through has_active_requests (pinned)
    engine = SimpleNamespace(
        _active_count=1, _active_count_lock=contextlib.nullcontext()
    )
    assert VLMEngine.has_active_requests(engine) is True
    engine._active_count = 0
    assert VLMEngine.has_active_requests(engine) is False
