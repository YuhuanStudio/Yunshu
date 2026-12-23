"""The tip-miss measurement of the serve log (B-117)."""

import importlib.util

from tests.support.harness_path import harness_path

spec = importlib.util.spec_from_file_location(
    "tip_misses", harness_path("tip_misses.py")
)
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)


def _event(t, cached, **hashes):
    return {
        "t_start": t,
        "t_end": t + 1,
        "model": "m",
        "cached_tokens": cached,
        "prefix_hash": {k.lstrip("n"): v for k, v in hashes.items()},
    }


def test_a_follow_up_without_its_opening_is_a_miss():
    events = [
        _event(0, 0, n4096="a", n8192="b"),
        _event(10, 9000, n4096="a", n8192="b"),  # restored
        _event(20, 0, n4096="a", n8192="c"),  # shares 4096, got nothing
        _event(30, 0, n4096="z"),  # a new conversation
        _event(5000, 0, n4096="z"),  # too long ago to count
    ]
    assert probe.measure(events) == (2, 1)
