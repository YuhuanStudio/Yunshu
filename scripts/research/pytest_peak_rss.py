"""pytest plugin: print the tests that raised the process peak RSS the most (find unit tests that need real memory).

    python -m pytest -p scripts.research.pytest_peak_rss -n 0 tests/unit -q   # one process, so the peak is per test order
Run it on the M3, never beside a GPU job on the M5.
"""

from __future__ import annotations

import resource
import sys

_PEAK: list[tuple[int, str]] = []
_LAST = [0]


def _maxrss_mb() -> int:
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r // (1024 * 1024) if sys.platform == "darwin" else r // 1024


def note(now_mb: int, nodeid: str) -> None:
    """Record a test that raised the peak (the peak only grows)."""
    if now_mb > _LAST[0]:
        _PEAK.append((now_mb - _LAST[0], nodeid))
        _LAST[0] = now_mb


def pytest_runtest_teardown(item, nextitem=None):
    note(_maxrss_mb(), item.nodeid)


def pytest_terminal_summary(terminalreporter):
    terminalreporter.section("tests that raised the peak RSS")
    for grew, node in sorted(_PEAK, reverse=True)[:20]:
        terminalreporter.write_line(f"+{grew} MB  {node}")
    terminalreporter.write_line(f"final peak RSS {_LAST[0]} MB")
