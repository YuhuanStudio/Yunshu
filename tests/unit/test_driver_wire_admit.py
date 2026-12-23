"""Row 71: the driver's admission records the APC lookup span as latency marks (fast path: apc_start / apc_end)."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_engine.batch_runner import BatchRunner, RunStats


class _Driver:
    layer = object()  # not a generic layer, so the media request is used
    can_draft = False
    apc = None
    finish_hook = None

    def add(self, req):
        return 0  # no cache hit


def test_admission_marks_the_apc_lookup_span(monkeypatch):
    r = BatchRunner.__new__(BatchRunner)
    r.driver = _Driver()
    r._background_driver = None
    r.drafter = None
    r.apc_manager = None
    r._driver_jobs = {}
    r._vocab_owner = None
    monkeypatch.setattr(r, "_media_request", lambda job: {}, raising=False)
    monkeypatch.setattr(r, "_driver_guide", lambda job: False, raising=False)
    monkeypatch.setattr(r, "_driver_extra_hash", lambda job: 0, raising=False)
    job = SimpleNamespace(
        ids=[1, 2, 3],
        max_tokens=8,
        sampling=None,
        processors=[],
        prompt_logprobs=None,
        adapter=None,
        speech_tap=None,
        logprobs=False,
        top_logprobs=0,
        allow_draft=False,
        ngram=False,
        guide=None,
        budget=None,
        cache_store=True,
        cache_plan=None,
        priority=0,
        stats=RunStats(request_id="req-1"),
    )
    r._admit_driver(job, False)
    marks = job.stats.latency_marks
    assert "apc_start" in marks and "apc_end" in marks
    assert marks["apc_start"] <= marks["apc_end"]
