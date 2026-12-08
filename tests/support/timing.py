"""Wall-clock tests (heartbeat counts within a window, poll latency budgets, subprocess timeouts) measure the machine
as much as the code. The hosted macOS runner is a slow shared VM, so they run on the M3 sweep, not there (ci-local emulates the runner and skips them too)."""

import os

import pytest

wall_clock = pytest.mark.skipif(
    bool(os.environ.get("GITHUB_ACTIONS")),
    reason="wall-clock bound: the hosted runner is a slow shared VM (runs on the M3 sweep)",
)
