"""Engine stats count every request once, on the streaming core (generate() folds it)."""

from __future__ import annotations

import asyncio

import pytest

from yunshu_engine.engine import Engine
from yunshu_engine.request import RequestOutput


def _engine(monkeypatch, outs, boom=False):
    eng = Engine.__new__(Engine)
    eng._model = object()
    eng._model_path = "local-model"
    eng._num_requests_processed = 0
    eng._total_reasoning_tokens = 0

    async def impl(self, messages=None, cancel_event=None, **kw):
        for o in outs:
            yield o
        if boom:
            raise RuntimeError("boom")

    monkeypatch.setattr(Engine, "_generate_stream_impl", impl)
    return eng


def _outs():
    return [
        RequestOutput(request_id="r", new_text="a", reasoning_tokens=3),
        RequestOutput(
            request_id="r",
            new_text="b",
            reasoning_tokens=7,
            finished=True,
            finish_reason="stop",
        ),
    ]


async def _drain(eng):
    return [
        o
        async for o in eng.generate_stream(messages=[{"role": "user", "content": "x"}])
    ]


def test_stream_counts_once_with_reasoning(monkeypatch):
    eng = _engine(monkeypatch, _outs())
    asyncio.run(_drain(eng))
    assert eng._num_requests_processed == 1
    assert eng._total_reasoning_tokens == 7


def test_generate_fold_counts_once(monkeypatch):
    eng = _engine(monkeypatch, _outs())
    asyncio.run(eng.generate(messages=[{"role": "user", "content": "x"}]))
    assert eng._num_requests_processed == 1
    assert eng._total_reasoning_tokens == 7


def test_failed_stream_still_counts(monkeypatch):
    eng = _engine(monkeypatch, _outs()[:1], boom=True)
    with pytest.raises(RuntimeError):
        asyncio.run(_drain(eng))
    assert eng._num_requests_processed == 1
