"""The idle store of a held reply asks again while the runner is busy."""

from yunshu_engine.batch_runner import BatchRunner


def test_a_busy_runner_is_asked_again_then_the_reply_is_stored():
    runner = object.__new__(BatchRunner)
    done: list[str] = []
    busy = [True, False]
    runner._busy_for_decode_store = lambda **_: busy.pop(0)
    runner._arm_decode_timer = lambda **_: done.append("again")
    runner._flush_decode_cache = lambda **_: done.append("stored")
    runner._decode_pending = pending = ("group", "job", [], None)
    runner._flush_decode_cache_if_idle(pending)
    runner._flush_decode_cache_if_idle(pending)
    assert done == ["again", "stored"]
    runner._flush_decode_cache_if_idle(("another",))  # no longer the held reply
    assert done == ["again", "stored"]
