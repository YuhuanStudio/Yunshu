"""The held-reply leak diagnostic names a closure that keeps the caches alive (it used to skip cells and report the
iterator over its own referrer list instead, which sent the 11-23 27B 262K leak hunt after a list_iterator)."""

from yunshu_engine.batch_runner import _holders


class _Cache:
    pass


def test_a_closure_over_the_cache_list_is_named():
    caches = [_Cache(), _Cache()]
    pending = ("group", "job", list(caches), "tail")

    def _schedule():
        return pending

    names = _holders(caches)
    assert any(n == f"closure of {_schedule.__qualname__}()" for n in names), names
    del _schedule


def test_no_closure_no_closure_name():
    caches = [_Cache()]
    keep = {"c": caches[0]}
    names = _holders(caches)
    assert not any(n.startswith("closure of") for n in names), names
    # the diagnostic's own iteration must never be reported as a holder (11-23: "holders: list_iterator")
    assert not any("list_iterator" in n for n in names), names
    del keep
