"""Pytest plugin: save every failed test (id, full traceback, captured output) as its own JSON file.

Load with ``pytest -p scripts.dev.pytest_failsave`` and set ``YUNSHU_FAIL_LOG_DIR``; without the variable it does nothing. A flaky failure
(A034, A035) used to leave only a line in a long log that CI threw away: with this the failing test id and its whole report are kept
(CI uploads the directory as an artifact on failure; ci-local copies it next to its other failure evidence).
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path


def pytest_runtest_logreport(report):
    out = os.environ.get("YUNSHU_FAIL_LOG_DIR")
    if not out or not report.failed:
        return
    d = Path(out)
    d.mkdir(parents=True, exist_ok=True)
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", report.nodeid)[-120:]
    doc = {
        "nodeid": report.nodeid,
        "phase": report.when,
        "duration_s": round(report.duration, 3),
        "worker": os.environ.get("PYTEST_XDIST_WORKER"),
        "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "longrepr": report.longreprtext,
        "sections": [[name, content] for name, content in report.sections],
    }
    n = len(list(d.glob(safe + ".*.json")))
    (d / f"{safe}.{n}.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
