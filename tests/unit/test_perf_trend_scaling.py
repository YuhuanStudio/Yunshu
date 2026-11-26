"""perf_trend_log.candidates parses only verdicts newer than the window; append scans the log once."""

import json
import os
import time

import pytest

from yunshu_verify import perf_trend_log as ptl


def make(results, n_old, n_new):
    now = time.time()
    for i in range(n_old + n_new):
        d = results / "ab" / f"run{i:05d}"
        d.mkdir(parents=True)
        (d / "verdict.json").write_text(
            json.dumps({"run_id": f"run{i:05d}", "overall": "NOPE", "ended": now})
        )
        if i < n_old:
            old = now - 90 * 86400
            os.utime(d / "verdict.json", (old, old))


@pytest.mark.parametrize("n", [20, 80, 320])
def test_old_verdicts_are_not_parsed(tmp_path, monkeypatch, n):
    make(tmp_path, n, 3)
    parsed = []
    real = json.loads
    monkeypatch.setattr(
        ptl.json, "loads", lambda *a, **k: parsed.append(1) or real(*a, **k)
    )
    since = time.strftime("%Y%m%d", time.localtime(time.time() - 14 * 86400))
    ptl.candidates(tmp_path, since)
    assert len(parsed) == 3  # old: n + 3


def test_append_skips_present_runs_and_keeps_separators(tmp_path):
    log = tmp_path / "log.md"
    log.write_text("# trend\n")

    def v(i):
        return {"run_id": f"r{i}"}, f"entry {i}\n\n<!-- yv-run: r{i} -->\n"

    assert ptl.append(log, [v(1), v(2)]) == ["r1", "r2"]
    assert ptl.append(log, [v(1), v(3)]) == ["r3"]
    assert log.read_text().count("<!-- yv-run:") == 3
