"""The stacks of a hung test (tests/support/slow_dump.py): main thread first, identical stacks folded."""

import sys
import threading

from tests.support import slow_dump


def test_main_first_and_identical_stacks_folded(tmp_path):
    release = threading.Event()

    def writer():
        release.wait()

    workers = [threading.Thread(target=writer) for _ in range(5)]
    for w in workers:
        w.start()
    log = tmp_path / "slow.log"
    try:
        slow_dump.arm("t::hangs", 0.05, str(log)).join()
    finally:
        release.set()
        for w in workers:
            w.join()
    text = log.read_text()
    assert text.startswith("=== t::hangs still running")
    assert text.index("main thread:") < text.index("5 thread(s)")


def test_a_hung_poll_says_what_the_batch_worker_holds(monkeypatch):
    from types import SimpleNamespace

    record = {"id": "batch_1", "status": "in_progress", "created_at": 1, "total": 2}
    fake = SimpleNamespace(
        ACTIVE=("validating", "in_progress"),
        runner=SimpleNamespace(autostart=False, _task=None),
        get_store=lambda: SimpleNamespace(
            list_batches=lambda api: [record] if api == "openai" else []
        ),
    )
    monkeypatch.setitem(sys.modules, "yunshu_gateway.routers.batches", fake)
    text = slow_dump.batch_state()
    assert "autostart=False" in text and "batch_1 in_progress" in text
