"""A drafter that stops being accepted raises an alarm (B-170)."""

from __future__ import annotations

from yunshu_console.poller import DeploymentWatch
from yunshu_gateway.draft_watch import DraftWatch


def _feed(w, rate, windows=1, model="m", mode="dflash"):
    for _ in range(windows):
        w.observe(
            model, {"mode": mode, "drafted": w.WINDOW, "accepted": int(w.WINDOW * rate)}
        )


def test_half_the_usual_acceptance_raises_and_recovery_clears(tmp_path):
    w = DraftWatch(tmp_path / "b.json")
    _feed(w, 0.6, 3)  # learnt
    _feed(w, 0.4)  # ordinary variation between kinds of text
    assert w.alarms() == []
    _feed(w, 0.2)
    (alarm,) = w.alarms()
    assert alarm["model"] == "m" and alarm["mode"] == "dflash"
    assert alarm["acceptance"] == 0.2 and 0.5 < alarm["baseline"] < 0.62
    _feed(w, 0.2, 40)  # a lasting loss does not become the new normal
    assert w.alarms()
    _feed(w, 0.35)
    assert w.alarms(), "not yet back"
    _feed(w, 0.55)
    assert w.alarms() == []


def test_the_baseline_survives_a_restart(tmp_path):
    path = tmp_path / "b.json"
    _feed(DraftWatch(path), 0.8, 3)
    after = DraftWatch(path)
    _feed(after, 0.1)
    assert after.alarms()[0]["baseline"] == 0.8


def test_little_traffic_no_drafts_and_a_weak_drafter_stay_silent(tmp_path):
    w = DraftWatch(tmp_path / "b.json")
    w.observe("m", {"mode": "mtp", "drafted": 10, "accepted": 0})
    w.observe("m", None)
    w.observe("m", {"drafted": None})
    assert w.alarms() == [] and not (tmp_path / "b.json").exists()
    _feed(w, 0.1, 3)
    _feed(w, 0.01)  # it never drafted well: nothing was lost
    assert w.alarms() == []


def test_the_console_records_it_once():
    watch = DeploymentWatch()
    drafters = [{"model": "m", "mode": "dflash"}]
    first = watch.update(0, 1, (), None, [], drafters)
    again = watch.update(1, 1, (), None, [], drafters)
    assert len(first["raised"]) == 1 and again["raised"] == []
    assert again["alerts"] == first["alerts"]
    assert watch.update(2, 1, (), None, [], [])["alerts"] == []


def test_hours_of_copied_text_then_prose_do_not_raise(tmp_path):
    """Edits accept near 98 % and prose far lower, for hours each (the range a week of production showed)."""
    w = DraftWatch(tmp_path / "b.json")
    _feed(w, 0.7, 3)
    _feed(w, 0.98, 20)
    _feed(w, 0.52, 20)  # the lowest window of that week
    assert w.alarms() == []
