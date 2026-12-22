"""Unloading the engine under a running reply ends that reply with an error: a consumer is never left waiting."""

from __future__ import annotations

import queue
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from yunshu_engine.batch_runner import BatchRunner


def _job():
    return SimpleNamespace(
        terminal=False,
        out=queue.Queue(),
        wake=None,
        generated=[],
        overflowed=False,
        abandoned=False,
        driver=None,
        first_delivery=None,
        stats=SimpleNamespace(generated=0),
    )


def _runner():
    r = BatchRunner.__new__(BatchRunner)
    r._lock = threading.Lock()
    r.ledger = MagicMock()
    r._busy_token = r._idle_owner = None
    r._ledger_owners = []
    r.memory_gate = None
    r.apc_manager = None
    r.driver = MagicMock()
    r.gc_guard = None
    r._vocab_owner = None
    r._driving = True
    running, queued = _job(), _job()
    r._driver_jobs = {id(running): running}
    r._pending = [queued]
    return r, running, queued


@pytest.mark.parametrize("call", ["close", "fail_active"])
def test_running_and_queued_jobs_get_a_terminal(call):
    r, running, queued = _runner()
    getattr(r, call)()
    for job in (running, queued):
        assert job.terminal
        assert isinstance(job.out.get_nowait(), BaseException)


def test_fail_active_releases_the_rows_and_refuses_later_submits():
    r, running, _ = _runner()
    driver = r.driver
    r.fail_active()
    driver.remove.assert_called_once_with(running, failed=False)
    late = _job()
    r.gc_guard = None
    r._submit(late)
    assert late.terminal and isinstance(late.out.get_nowait(), BaseException)
    assert not r._pending


def test_the_stop_reaches_a_client_as_a_retryable_503():
    from yunshu_engine.memory_admission import memory_limit_error, refusal_text
    from yunshu_gateway.wire.errors import anthropic_error, classify, openai_error

    r, running, _ = _runner()
    r.fail_active()
    exc = running.out.get_nowait()
    # the engine reports failures as text: the type must survive the round trip
    back = memory_limit_error(refusal_text(exc))
    info = classify(back)
    assert (info.status, info.retryable) == (503, True)
    assert openai_error(back)[0] == 503
    status, body = anthropic_error(back)
    assert status == 503 and body["error"]["type"] == "overloaded_error"
