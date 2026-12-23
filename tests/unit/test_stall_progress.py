"""A step that sits on one line while GPU layers complete is a long step; only one without progress is a stall."""

import logging
import threading
import time

from yunshu_engine import stall_reporter


def _run(work, caplog):
    stop = threading.Event()
    watcher = threading.Thread(
        target=stall_reporter.watch,
        args=(stop,),
        kwargs={"tick": 0.02, "stall": 0.2},
    )
    worker = threading.Thread(target=work, name="mlx-global_test")
    with caplog.at_level(logging.INFO, logger="yunshu_engine.stall_reporter"):
        watcher.start()
        worker.start()
        worker.join(10)
        stop.set()
        watcher.join(10)
    return [r.getMessage() for r in caplog.records]


def test_progressing_layers_are_not_a_stall(caplog):
    def work():
        end = time.monotonic() + 0.8
        while time.monotonic() < end:
            stall_reporter.progress(), time.sleep(0.02)  # one line: the same stack

    lines = _run(work, caplog)
    assert [x for x in lines if x.startswith("stall:")] == []
    assert len([x for x in lines if x.startswith("long step:")]) == 1


def test_no_progress_is_still_reported(caplog):
    def work():
        time.sleep(0.8)

    assert len([x for x in _run(work, caplog) if x.startswith("stall:")]) == 1
