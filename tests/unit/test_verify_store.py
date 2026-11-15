"""Result store: the JSONL event files are the truth and the sqlite index is rebuildable from them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify.store import ResultStore  # noqa: E402


def dump(store):
    return {
        t: store.db.execute(f"SELECT * FROM {t} ORDER BY 1,2").fetchall()
        for t in ("runs", "sessions", "cells", "metrics", "coverage")
    }


def fill(store):
    store.append(
        "r1",
        {
            "t": "run",
            "run_id": "r1",
            "commit_sha": "abc",
            "tier": "quick",
            "device": "m5",
            "verdict": "PASS",
            "gpu_s": 12.5,
        },
    )
    store.append(
        "r1",
        {
            "t": "session",
            "session_id": "s1",
            "run_id": "r1",
            "model": "m",
            "loads": 1,
            "reloads": 1,
        },
    )
    store.append(
        "r1",
        {
            "t": "cell",
            "run_id": "r1",
            "cell_id": "c1",
            "session_id": "s1",
            "model": "m",
            "variant": "",
            "status": "PASS",
            "probes": 1,
            "probes_json": {"a": 1},
        },
    )
    store.append(
        "r1",
        {
            "t": "metric",
            "run_id": "r1",
            "cell_id": "c1",
            "name": "decode_tps",
            "value": 80.2,
            "unit": "tok/s",
            "n": 3,
            "noise": 0.4,
        },
    )
    store.append(
        "r1",
        {
            "t": "coverage",
            "run_id": "r1",
            "item_id": "route:GET /a",
            "status": "PASS",
            "cell_ids": ["c1"],
        },
    )


def test_append_then_reindex_gives_the_same_index(tmp_path):
    s = ResultStore(tmp_path)
    fill(s)
    live = dump(s)
    assert live["cells"][0][5] == "PASS" and live["metrics"][0][3] == 80.2
    assert s.reindex() == 5
    assert dump(s) == live


def test_unknown_event_and_status_are_rejected(tmp_path):
    s = ResultStore(tmp_path)
    with pytest.raises(ValueError):
        s.append("r", {"t": "log", "text": "raw logs are not stored"})
    with pytest.raises(ValueError):
        s.append(
            "r",
            {
                "t": "cell",
                "run_id": "r",
                "cell_id": "c",
                "model": "m",
                "variant": "",
                "status": "GREEN",
            },
        )
    assert not (
        tmp_path / "runs" / "r"
    ).exists()  # nothing was written for either rejected event


def test_rewriting_a_cell_replaces_it(tmp_path):
    s = ResultStore(tmp_path)
    base = {"t": "cell", "run_id": "r", "cell_id": "c", "model": "m", "variant": ""}
    s.append("r", {**base, "status": "INFRA"})
    s.append("r", {**base, "status": "PASS"})
    assert s.db.execute("SELECT status FROM cells").fetchall() == [("PASS",)]
    s.reindex()
    assert s.db.execute("SELECT status FROM cells").fetchall() == [("PASS",)]
