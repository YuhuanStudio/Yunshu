"""A loop that runs for the life of the server goes on after a tick that failed, and says so once."""

import asyncio
import contextlib
import logging
import threading

import pytest

from yunshu_common.background import FailedTicks


def messages(caplog):
    return [r for r in caplog.records if "not logged again" in r.getMessage()]


def test_one_kind_of_failure_is_logged_once_with_its_traceback(caplog):
    failed = FailedTicks(logging.getLogger("t"), "a tick")
    for i in range(3):
        try:
            raise ValueError(f"number {i}")  # the text changes, the fault does not
        except ValueError:
            failed()
    try:
        raise KeyError("another")
    except KeyError:
        failed()
    assert len(messages(caplog)) == 2 and all(r.exc_info for r in messages(caplog))


def test_the_job_leases_loop_goes_on(monkeypatch, caplog):
    from yunshu_gateway import job_leases

    monkeypatch.setattr(job_leases, "TICK_S", 0.001)
    ticks = []

    async def tick(self, looked):
        ticks.append(looked)
        if len(ticks) < 4:
            raise ImportError("half-made module")
        raise asyncio.CancelledError

    monkeypatch.setattr(job_leases.LeaseLoop, "_tick", tick)
    loop = job_leases.LeaseLoop.__new__(job_leases.LeaseLoop)
    loop._wake = asyncio.Event()
    loop._tick_failed = FailedTicks(job_leases.logger, "a job-lease tick")
    with contextlib.suppress(asyncio.CancelledError):
        asyncio.run(loop._run())
    assert len(ticks) == 4 and len(messages(caplog)) == 1


def test_the_footprint_sampler_goes_on(caplog):
    from yunshu_engine.footprint_sampler import FootprintSampler

    readings, done = [], threading.Event()

    def read():
        readings.append(1)
        if len(readings) == 2:
            raise OSError("no reading")
        if len(readings) > 3:
            done.set()
        return 5

    sampler = FootprintSampler(0.001, read).start()
    try:
        assert done.wait(5)
    finally:
        sampler.stop()
    assert len(messages(caplog)) == 1


def test_the_console_history_writer_goes_on(tmp_path, caplog):
    from yunshu_console.store import HistoryStore

    store = HistoryStore.__new__(HistoryStore)
    store._stop, store.flush_s, calls = threading.Event(), 0.001, []

    def flush():
        calls.append(1)
        if len(calls) > 2:
            store._stop.set()
        raise KeyError("a row without a column")

    store.flush = flush
    store._run()
    assert len(calls) == 3 and len(messages(caplog)) == 1


def test_the_mcp_config_watcher_goes_on(monkeypatch, caplog):
    from yunshu_engine import mcp_client

    monkeypatch.setattr(mcp_client, "_SIGN_IN_LOOK_S", 0.001)
    manager = mcp_client.MCPClientManager.__new__(mcp_client.MCPClientManager)
    manager._stop_watching, manager._signature, seen = asyncio.Event(), None, []

    def signature():
        seen.append(1)
        if len(seen) > 2:
            manager._stop_watching.set()
        raise TypeError("an unexpected shape")

    manager._file_signature = signature
    asyncio.run(manager._watch_file())
    assert len(seen) == 3 and len(messages(caplog)) == 1


@pytest.mark.parametrize("error", [RuntimeError, OSError, ValueError])
async def test_the_mcp_watcher_retries_a_reload_that_failed_without_another_edit(
    monkeypatch, caplog, error
):
    from yunshu_engine import mcp_client

    monkeypatch.setattr(mcp_client, "_SIGN_IN_LOOK_S", 0.001)
    manager = mcp_client.MCPClientManager()
    manager._signature = ("old",)
    monkeypatch.setattr(manager, "_file_signature", lambda: ("new",))
    attempts = []

    async def reload():
        attempts.append(1)
        if len(attempts) == 1:
            raise error("configuration reload failed")
        manager._stop_watching.set()

    monkeypatch.setattr(manager, "reload", reload)
    task = asyncio.create_task(manager._watch_file())
    try:
        await asyncio.wait_for(manager._stop_watching.wait(), 0.2)
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task
    assert len(attempts) == 2 and len(messages(caplog)) == 1


async def test_an_edit_during_mcp_retirement_is_not_marked_as_loaded(
    tmp_path, monkeypatch
):
    from yunshu_engine import mcp_client

    path = tmp_path / "mcp.json"
    path.write_text('{"mcpServers": {}}')
    manager = mcp_client.MCPClientManager()
    manager._config_path = str(path)
    old = mcp_client.MCPServerConnection(
        mcp_client.MCPServerConfig("old", enabled=False)
    )
    manager._servers = {"old": old}

    async def close():
        path.write_text(
            '{"mcpServers": {"new": {"command": "unused", "disabled": true}}}'
        )

    monkeypatch.setattr(old, "close", close)
    await manager.reload()
    assert not manager._servers  # the first edit was loaded
    assert (
        manager._signature != manager._file_signature()
    )  # the second still needs a look
    await manager.reload()
    assert "new" in manager._servers
