"""A B-605 sentinel that looks like a test run: ``SIGNAL_SENTINEL_LOG=log python -m pytest scripts/dev/sentinel_pytest.py``.

It sleeps for ``SIGNAL_SENTINEL_HOURS`` (6) and writes who signals it."""

from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

from yunshu_common import signal_sender


@pytest.mark.timeout(0)
def test_sentinel():
    log = os.environ.get("SIGNAL_SENTINEL_LOG")
    if not log:
        pytest.skip("SIGNAL_SENTINEL_LOG is not set")
    assert signal_sender.watch(Path(log))
    end = time.monotonic() + float(os.environ.get("SIGNAL_SENTINEL_HOURS", "6")) * 3600
    while time.monotonic() < end:
        time.sleep(30)
