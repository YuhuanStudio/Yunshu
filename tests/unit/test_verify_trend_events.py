"""P1: a REGRESSION flag of the trend history becomes one unread digest the lead's line_watch wakes on (severity 3), once; the first refresh of
a store only records what is already flagged; a flag says which runtime era / method it was measured in (T0)."""

from __future__ import annotations

import contextlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from tests.unit.test_verify_trend_history import store, verdict  # noqa: E402
from yunshu_verify import abrun, trend  # noqa: E402

PIN = trend.ERAS[0][0]


def runs(values, t0=PIN + 10, model_tag=""):
    return [
        verdict(f"r{i}{model_tag}", t0 + i, "a", f"c{i}{model_tag}", v, v)
        for i, v in enumerate(values)
    ]


def queue(root):
    p = root / "digests" / "UNREAD.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def test_first_refresh_only_seeds_then_a_new_regression_wakes_once(tmp_path):
    good = [60, 61, 60, 59, 60, 61, 60]
    root = store(tmp_path, runs(good + [50, 49]))
    assert (
        trend.report_regressions(root, all_commits=True) == []
    )  # already flagged when the store was first seen
    assert queue(root) == []
    d = root / "ab" / "r9"
    d.mkdir()
    (d / "verdict.json").write_text(
        json.dumps(runs(good + [50, 49, 48])[-1] | {"run_id": "r9"})
    )
    evs = trend.report_regressions(root, all_commits=True)
    assert len(evs) == 1
    q = queue(root)
    assert (
        len(q) == 1
        and q[0]["severity"] == 3
        and q[0]["overall"] == "REGRESSION"
        and q[0]["event"] == "unread"
    )
    assert "decode:prose" in q[0]["title"] and trend.ERAS[0][1] in q[0]["title"]
    assert (
        trend.report_regressions(root, all_commits=True) == [] and len(queue(root)) == 1
    )  # not twice


def test_line_watch_condition_wakes_on_it(tmp_path):
    """line_watch wakes on overall FAIL or severity >= 3 of an unread line; a regression event satisfies the second."""
    root = store(tmp_path, runs([60, 61, 60, 59, 60, 61, 60]))
    trend.report_regressions(root, all_commits=True)
    for i, v in enumerate([50, 49]):
        d = root / "ab" / f"x{i}"
        d.mkdir()
        (d / "verdict.json").write_text(
            json.dumps(verdict(f"x{i}", PIN + 100 + i, "a", f"x{i}", v, v))
        )
    trend.report_regressions(root, all_commits=True)
    e = queue(root)[0]
    assert e["overall"] == "FAIL" or int(e["severity"]) >= 3


def test_flag_names_an_earlier_era_level_shift(tmp_path):
    earlier = runs([80] * 7, t0=PIN - 1000, model_tag="e")
    now = runs([60, 61, 60, 59, 60, 61, 60], t0=PIN + 10)
    root = store(tmp_path, earlier + now)
    trend.report_regressions(root, all_commits=True)
    for i, v in enumerate([50, 49]):
        d = root / "ab" / f"y{i}"
        d.mkdir()
        (d / "verdict.json").write_text(
            json.dumps(verdict(f"y{i}", PIN + 200 + i, "a", f"y{i}", v, v))
        )
    evs = trend.report_regressions(root, all_commits=True)
    assert any("runtime era" in n and "pre-pin" in n for e in evs for n in e["notes"])


def test_a_method_change_splits_the_series(tmp_path, monkeypatch):
    monkeypatch.setattr(trend, "METHODS", ((PIN + 1000, "m1"),))
    root = store(
        tmp_path,
        runs([60] * 3, t0=PIN + 10) + runs([40] * 3, t0=PIN + 2000, model_tag="n"),
    )
    rows = trend.collect(root)
    assert {r["method"] for r in rows} == {"m0", "m1"}
    assert len(trend.series(rows)) == 2


def test_ingest_refreshes_the_trend(tmp_path, monkeypatch):
    """The hook: abrun's store ingest calls trend.report_regressions after the digest, against its own store."""
    from types import SimpleNamespace

    from yunshu_verify import digest
    from yunshu_verify.store import runs as run_tables

    calls = []
    monkeypatch.setattr(run_tables, "ingest_ab", lambda *a, **k: None)
    monkeypatch.setattr(run_tables, "fingerprint", lambda *a, **k: {})
    monkeypatch.setattr(digest, "build", lambda db, rid: None)
    monkeypatch.setattr(
        trend, "report_regressions", lambda root, repo: calls.append(root)
    )
    me = SimpleNamespace(
        results=str(tmp_path / "store"),
        run_id="r1",
        cand=SimpleNamespace(commit="c", dirty=False),
        base=SimpleNamespace(commit="b"),
        a=SimpleNamespace(label="l"),
        suite_name="s",
        rounds_state={},
        gpu_s=0.0,
        entry={"id": "m"},
        log=lambda *a: None,
    )
    with contextlib.suppress(
        AttributeError
    ):  # the per-cell records after the hook are not under test
        abrun.Runner.ingest(me, {"stages": []}, 0.0)
    assert calls == [tmp_path / "store"]
