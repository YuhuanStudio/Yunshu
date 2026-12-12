import logging
import threading
import time

from yunshu_engine import stall_reporter


def test_a_thread_stuck_on_one_line_is_reported_once(caplog):
    release = threading.Event()
    stop = threading.Event()

    def stuck():
        release.wait(5)  # one line, not the executor's idle wait

    t = threading.Thread(target=stuck, name="mlx-global_0")
    t.start()
    w = threading.Thread(
        target=stall_reporter.watch, args=(stop,), kwargs={"tick": 0.02, "stall": 0.15}
    )
    with caplog.at_level(logging.WARNING, logger="yunshu_engine.stall_reporter"):
        w.start()
        time.sleep(0.5)
        release.set()
        t.join()
        stop.set()
        w.join()
    msgs = [r.getMessage() for r in caplog.records]
    assert len(msgs) == 1
    assert "stall: thread mlx-global_0" in msgs[0] and "in stuck" in msgs[0]


def test_other_threads_are_not_watched(caplog):
    release = threading.Event()
    stop = threading.Event()
    t = threading.Thread(target=lambda: release.wait(5), name="apc-writer")
    t.start()
    w = threading.Thread(
        target=stall_reporter.watch, args=(stop,), kwargs={"tick": 0.02, "stall": 0.1}
    )
    with caplog.at_level(logging.WARNING, logger="yunshu_engine.stall_reporter"):
        w.start()
        time.sleep(0.3)
        release.set()
        t.join()
        stop.set()
        w.join()
    assert not caplog.records


def test_a_loop_that_keeps_stepping_through_the_same_line_is_not_a_stall(caplog):
    stop = threading.Event()
    done = threading.Event()

    def stepping():
        while not done.is_set():
            stall_reporter.beat()
            time.sleep(0.01)  # every step waits at this same line

    t = threading.Thread(target=stepping, name="mlx-global_0")
    t.start()
    w = threading.Thread(
        target=stall_reporter.watch, args=(stop,), kwargs={"tick": 0.02, "stall": 0.15}
    )
    with caplog.at_level(logging.WARNING, logger="yunshu_engine.stall_reporter"):
        w.start()
        time.sleep(0.5)
        done.set()
        t.join()
        stop.set()
        w.join()
    assert not caplog.records


def test_the_sample_does_not_keep_the_sampled_threads_locals_alive():
    """``watch`` kept its last ``sys._current_frames()`` sample across the sleep: the sampled MLX thread's frames (every local, a
    whole language model in production) stayed alive after the work returned, so an unload right after a forward left the weights
    in memory (49.6 GiB at the fused-head fixture's teardown). Fails on main."""
    import gc
    import threading
    import time
    import weakref

    from yunshu_engine import stall_reporter as sr

    class Big:
        pass

    release, started, holder = threading.Event(), threading.Event(), {}

    def work():
        big = Big()
        holder["ref"] = weakref.ref(big)
        started.set()
        release.wait(10)

    worker = threading.Thread(target=work, name=sr.THREAD_PREFIX + "-t")
    stop = threading.Event()
    reporter = threading.Thread(
        target=sr.watch, args=(stop,), kwargs={"tick": 0.5, "stall": 99}, daemon=True
    )
    worker.start()
    started.wait(5)
    reporter.start()
    time.sleep(0.7)  # one sample taken at 0.5 s; the next at 1.0 s
    release.set()
    worker.join(5)
    gc.collect()
    alive = holder["ref"]() is not None
    stop.set()
    assert not alive
