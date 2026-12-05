"""The worktree sweep never removes a worktree a pin, the verify tool or an owner still needs."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "worktree_sweep",
    Path(__file__).resolve().parents[2] / "scripts/dev/worktree_sweep.py",
)
ws = importlib.util.module_from_spec(spec)
sys.modules["worktree_sweep"] = ws
spec.loader.exec_module(ws)

B = "/b"
KW = dict(
    build=B, main_checkout="/m", this_checkout="/b/wt/me", pins=set(), min_age_h=48
)


def wt(path, **k):
    base = dict(path=path, exists=True, dirty=0, age_h=100, kept_by_ref=True)
    return ws.Worktree(**{**base, **k})


def test_a_clean_old_kept_worktree_is_removable():
    assert ws.decide(wt("/b/wt/old"), **KW) == ""


def test_every_guard_keeps_the_worktree():
    for k, why in [
        (dict(dirty=2), "dirty"),
        (dict(age_h=3), "recent"),
        (dict(kept_by_ref=False), "kept"),
        (dict(locked=True), "locked"),
        (dict(live_process=True), "process"),
        (dict(exists=False), "missing"),
    ]:
        assert why in ws.decide(wt("/b/wt/x", **k), **KW), why
    assert ws.decide(wt("/m"), **KW) and ws.decide(wt("/b/wt/me"), **KW)
    assert "verify/trees" in ws.decide(wt("/b/verify/trees/abc"), **KW)
    assert "snapshots" in ws.decide(wt("/b/snapshots/s1"), **KW)
    assert "outside" in ws.decide(wt("/elsewhere/x"), **KW)


def test_a_worktree_named_by_a_pin_file_is_kept(tmp_path):
    comp = tmp_path / "competitors/compsync/fullcmp-1103"
    comp.mkdir(parents=True)
    (comp / "yunshu_pb2_pin.json").write_text(
        json.dumps(
            {
                "worktree": "/b/wt-fullcmp-pb2",
                "venv": "/b/venv-x",
                "nested": {"python": "/b/venv-y/bin/python"},
            }
        )
    )
    pins = ws.pinned_paths(tmp_path / "competitors")
    assert (
        ws.decide(wt("/b/wt-fullcmp-pb2"), **{**KW, "pins": pins})
        == "named by a *_pin.json"
    )
    assert ws.is_pinned(
        "/b/venv-y", pins
    )  # a path inside a pinned venv protects its parent
    assert ws.decide(wt("/b/wt-other"), **{**KW, "pins": pins}) == ""
