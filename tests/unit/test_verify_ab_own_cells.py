"""The A/B worker runs restart-style cells on the arm's own tree and tags their events with the arm's variant (the stage reads them by variant)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import abrun, session  # noqa: E402
from yunshu_verify.executors import Outcome  # noqa: E402
from yunshu_verify.spec import Cell  # noqa: E402


class FakeServer:
    def __init__(self, *a, **k):
        self.stopped = False
        self.log = Path("/nonexistent")
        self.model_id = "m"
        self.model_dir = Path(".")

    def wait_ready(self):
        return 0.0

    def client(self):
        return None

    def stop(self):
        self.stopped = True


def own_cell():
    return Cell(
        id="own_cell",
        covers=("x",),
        level="L1",
        kind="restart_case",
        target=("server",),
        env=(("VERIFY_OWN_SERVER", "1"),),
    )


def spec(tmp_path):
    return {
        "run_id": "r",
        "round": 0,
        "model": "qwen3.8-27b-oq4e-mtp",
        "model_dir": str(tmp_path),
        "capture_dir": str(tmp_path / "cap"),
        "log_dir": str(tmp_path / "logs"),
        "arms": [
            {"name": "cand", "tree": "/arm/tree", "env": {}, "cells": ["own_cell"]}
        ],
    }


def test_an_arm_of_own_server_cells_starts_no_session_server_and_tags_the_events_with_the_arm_variant(
    tmp_path, monkeypatch
):
    made, calls, events = [], [], []
    monkeypatch.setattr(
        abrun,
        "pick_cells",
        lambda ids, traits, overrides=None: abrun.runner.Plan([own_cell()], []),
    )

    def fake_own(entry, cells, env, sid, base, items, emit, **kw):
        calls.append((kw.get("arm"), [c.id for c in cells]))
        for e in abrun.runner.cell_events(
            "r", sid, entry["id"], cells[0], Outcome("PASS"), 0.1
        ):
            emit(e)
        return ["PASS"]

    monkeypatch.setattr(session, "_run_own_server_cells", fake_own)
    abrun.worker(
        spec(tmp_path),
        events.append,
        server_factory=lambda *a, **k: made.append(1) or FakeServer(),
    )
    assert made == [], "no session server for an arm whose cells all start their own"
    assert calls == [({"tree": "/arm/tree", "python": None}, ["own_cell"])]
    cells = [e for e in events if e["t"] == "cell"]
    assert [(e["cell_id"], e["variant"], e["arm"]) for e in cells] == [
        ("own_cell", "cand.r0", "cand")
    ], "the stage reads an arm's cells by variant"


def test_an_own_server_only_arm_still_reports_the_cells_the_model_cannot_run_as_na(
    tmp_path, monkeypatch
):
    """A tiny checkpoint plans one own-server cell and N/A for the rest; the N/A cells must reach the events or the apc stage calls them missing (INFRA)."""
    events = []
    na_cell = Cell(
        id="na_cell",
        covers=("x",),
        level="L1",
        kind="restart_case",
        target=("server",),
    )
    monkeypatch.setattr(
        abrun,
        "pick_cells",
        lambda ids, traits, overrides=None: abrun.runner.Plan(
            [own_cell()], [(na_cell, "tier:t2")]
        ),
    )
    monkeypatch.setattr(session, "_run_own_server_cells", lambda *a, **k: ["PASS"])
    abrun.worker(
        spec(tmp_path), events.append, server_factory=lambda *a, **k: FakeServer()
    )
    got = {(e["cell_id"], e["status"]) for e in events if e.get("t") == "cell"}
    assert ("na_cell", "N/A") in got
