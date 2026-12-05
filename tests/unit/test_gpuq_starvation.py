"""A p<0 job that waited STARVE_S gets one bounded admission per lane per window; never preempts (VERIFY2 b44)."""

import importlib
import sys
from pathlib import Path

import pytest

DEV = Path(__file__).resolve().parents[2] / "scripts" / "dev"
NOW = 1_000_000.0
H = 3600.0


@pytest.fixture
def q(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUQ_DIR", str(tmp_path))
    sys.path.insert(0, str(DEV))
    import gpuq as module

    module = importlib.reload(module)
    clock = [NOW]
    monkeypatch.setattr(module.clock, "now", lambda: clock[0])
    monkeypatch.setattr(module.time, "time", lambda: clock[0])
    monkeypatch.setattr(module.gpuq_policy, "_patch_job", lambda *a, **k: None)
    monkeypatch.setattr(module.gpuq_policy, "STARVE_S", 4 * H)
    monkeypatch.setattr(module.gpuq_policy, "STARVE_WINDOW_S", 6 * H)
    monkeypatch.setattr(module.gpuq_policy, "STARVE_PRIORITY", 2)
    module.clock = clock
    return module


def mk(i, prio, wait=10, owner="line", **kw):
    base = {
        "id": i,
        "label": i,
        "state": "pending",
        "submitted": NOW - wait,
        "priority": prio,
        "timeout_s": 3600,
        "cwd": "/x/owner",
        "env": {"GPUQ_OWNER": owner},
        "device": "m5",
    }
    return {**base, **kw}


def stream(n=3, prio=1):
    return [mk(f"s{i}", prio, wait=30, owner="busy") for i in range(n)]


def test_young_backlog_loses_to_p1_stream(q):
    jobs = [*stream(), mk("bk", -1, wait=3 * H)]
    assert q._admit(jobs, q.ServingGate())["id"].startswith("s")


def test_starved_backlog_beats_p0_and_p1_stream(q):
    jobs = [*stream(), mk("p0", 0, wait=30), mk("bk", -1, wait=5 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"
    assert jobs[-1].get("starved_admit")


def test_bounded_priority_p3_still_wins(q):
    jobs = [mk("hi", 3, wait=30), mk("bk", -1, wait=5 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "hi"


def test_gate_job_still_first(q):
    jobs = [mk("g", 2, wait=30, gate=True), mk("bk", -1, wait=5 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "g"


def test_one_per_window_counts_from_end_and_survives_restart(q):
    prev = mk(
        "prev", -1, state="done", started=NOW - 2 * H, ended=NOW - H, starved_admit=True
    )
    jobs = [prev, *stream(), mk("bk", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"].startswith("s")
    q.clock[0] = NOW + 5.5 * H  # window (6 h) after prev ended
    jobs = [prev, *stream(), mk("bk", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"


def test_no_second_while_one_running(q):
    run = mk("run", -1, state="running", started=NOW - 10, starved_admit=True)
    jobs = [run, *stream(), mk("bk2", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"].startswith("s")


def test_other_lane_is_independent(q):
    prev = mk(
        "prev",
        -1,
        state="done",
        started=NOW - H,
        ended=NOW - 60,
        starved_admit=True,
        device="m3",
    )
    jobs = [prev, *stream(), mk("bk", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"


def test_oldest_starved_first(q):
    jobs = [mk("b1", -1, wait=5 * H), mk("b2", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate())["id"] == "b2"


def test_starved_never_preempts(q):
    jobs = [mk("bk", -1, wait=9 * H)]
    assert q._admit(jobs, q.ServingGate(), preempt=True) is None
    assert q.gpuq_policy.starved_job(jobs, jobs, NOW) is jobs[0]
    assert q._preempting(jobs) == []


def test_starved_bypasses_line_hold(q):
    running = mk(
        "held", 1, owner="busy", state="done", started=NOW - 600, ended=NOW - 5
    )
    jobs = [
        running,
        mk("s", 1, wait=30, owner="busy"),
        mk("bk", -1, wait=9 * H, owner="other"),
    ]
    assert q._admit(jobs, q.ServingGate())["id"] == "bk"


def test_no_backlog_no_change(q):
    jobs = stream()
    assert q._admit(jobs, q.ServingGate())["id"].startswith("s")


# --- superseded starved jobs are cancelled, never admitted; under-declared memory is raised and flagged ---


@pytest.fixture
def sup(q, monkeypatch):
    patched = []
    monkeypatch.setattr(
        q.gpuq_policy,
        "_patch_job",
        lambda path, **kw: patched.append((Path(path).stem, kw)),
    )
    monkeypatch.setattr(q.gpuq_policy, "STALE_COMMITS", 60)
    behind = {"n": 10}
    monkeypatch.setattr(q.gpuq_policy, "commits_behind", lambda sha, now: behind["n"])
    q.behind = behind
    q.patched = patched
    return q


def snap(sha, line="line-x", **kw):
    return {
        "cwd": f"/b/snapshots/{sha}",
        "env": {"GPUQ_OWNER": "line", "YV_LINE": line},
        **kw,
    }


def test_stale_public_measurement_is_cancelled_not_admitted(sup):
    sup.behind["n"] = 114
    old = mk(
        "pub",
        -1,
        wait=23 * H,
        label="ab-pub-live-27b-speed-speed.pairs",
        **snap("bff29802fba0"),
    )
    jobs = [*stream(), old]
    assert sup._admit(jobs, sup.ServingGate())["id"].startswith("s")
    assert old["cancel"] and old["cancel_reason"].startswith("superseded")
    assert not old.get("starved_admit")
    assert any(i == "pub" and kw.get("cancel") for i, kw in sup.patched)


def test_fresh_tree_measurement_is_admitted(sup):
    sup.behind["n"] = 20
    old = mk(
        "pub",
        -1,
        wait=5 * H,
        label="ab-pub-live-27b-speed-speed.pairs",
        **snap("bff29802fba0"),
    )
    assert sup._admit([*stream(), old], sup.ServingGate())["id"] == "pub"


def test_stale_non_measurement_label_is_not_cancelled(sup):
    sup.behind["n"] = 500
    old = mk(
        "kld", -1, wait=5 * H, label="recover-spec-tree-auto", **snap("aaaaaaaaaaaa")
    )
    assert sup._admit([*stream(), old], sup.ServingGate())["id"] == "kld"


def test_line_newer_head_cancels_starved_job(sup):
    old = mk("gate-old", -1, wait=9 * H, label="ab-xyz-gate", **snap("111111111111"))
    new = mk("gate-new", -1, wait=H, label="ab-xyz-gate", **snap("222222222222"))
    jobs = [*stream(), old, new]
    sup._admit(jobs, sup.ServingGate())
    assert old["cancel"] and not new.get("cancel")


def test_other_line_does_not_supersede(sup):
    old = mk("o", -1, wait=9 * H, label="ab-xyz-gate", **snap("111111111111", line="a"))
    new = mk("n", -1, wait=H, label="ab-xyz-gate", **snap("222222222222", line="b"))
    sup._admit([*stream(), old, new], sup.ServingGate())
    assert not old.get("cancel")


def test_young_job_never_checked(sup):
    sup.behind["n"] = 999
    young = mk("y", -1, wait=H, label="ab-pub-speed", **snap("bff29802fba0"))
    sup._admit([*stream(), young], sup.ServingGate())
    assert not young.get("cancel")


def test_higher_priorities_untouched(sup):
    sup.behind["n"] = 999
    hi = mk("hi", 1, wait=9 * H, label="ab-pub-speed", **snap("bff29802fba0"))
    sup._admit([hi], sup.ServingGate())
    assert not hi.get("cancel")


def test_measured_peak_raises_need_for_same_label(q, monkeypatch):
    done = mk(
        "d",
        -1,
        state="done",
        started=NOW - 3000,
        ended=NOW - 100,
        peak_gb=84.7,
        mem_gb=70,
        label="ab-pub-live-27b-speed-speed.pairs",
    )
    nxt = mk("n", -1, mem_gb=70, label="ab-pub-live-27b-speed-speed.pairs")
    monkeypatch.setattr(q.gpuq_policy, "_jobs", lambda: [done, nxt])
    # the real machine's RAM must not decide the test
    monkeypatch.setattr(q.gpuq_overrun, "budget_gb", lambda r: 500.0)
    q.gpuq_policy._LEARNED.update(t=-1e18)
    assert q.gpuq_policy._need_gb(nxt) == 84.7


def test_digest_flags_underdeclared_memory(tmp_path):
    sys.path.insert(0, str(DEV))
    import gpuq_digest as d

    jobs = tmp_path / "jobs"
    jobs.mkdir()
    import json

    base = {
        "id": "j1",
        "label": "x-a",
        "state": "done",
        "rc": 0,
        "ended": 100.0,
        "started": 10.0,
        "peak_gb": 84.7,
        "mem_gb": 70.0,
    }
    (jobs / "j1.json").write_text(json.dumps(base))
    (jobs / "j2.json").write_text(json.dumps({**base, "id": "j2", "peak_gb": 70.5}))
    res = d.collect(tmp_path, 0.0, 1000.0)
    flagged = {e["id"]: e["issues"] for e in res["problems"]}
    assert "j2" not in flagged
    assert "under-declared" in flagged["j1"][0] and ">= 88" in flagged["j1"][0]


def test_queue_depth_by_line(q):
    import gpuq_views as v

    def j(i, st, line, t, **kw):
        return {
            "id": i,
            "state": st,
            "env": {"YV_LINE": line} if line else {"GPUQ_OWNER": "own"},
            "timeout_s": t * 60,
            "submitted": NOW,
            **kw,
        }

    jobs = [
        j("a", "pending", "line-a", 60),
        j("b", "pending", "line-a", 30),
        j("c", "running", "line-b", 100, started=NOW - 40 * 60),
        j("d", "pending", None, 5),
        j("e", "done", "line-a", 999),
        j("f", "pending", "line-a", 999, cancel=True),
    ]
    assert v.line_depth(jobs, NOW) == [
        ("line-a", 2, 0, 90.0),
        ("line-b", 0, 1, 60.0),
        ("own", 1, 0, 5.0),
    ]


def test_timeout_warning_when_declared_far_above_label_history():
    import gpuq_views as v

    def done(i, mins):
        return {
            "id": i,
            "label": "ab-speed-27b",
            "state": "done",
            "rc": 0,
            "started": 1000,
            "ended": 1000 + mins * 60,
        }

    hist = [done("a", 8), done("b", 10), done("c", 9)]
    big = {
        "id": "p",
        "label": "ab-speed-27b",
        "state": "pending",
        "timeout_s": 120 * 60,
    }
    ok = {"id": "q", "label": "ab-speed-27b", "state": "pending", "timeout_s": 30 * 60}
    new = {"id": "r", "label": "never-seen", "state": "pending", "timeout_s": 600 * 60}
    w = v.timeout_warnings(hist + [big, ok, new])
    assert len(w) == 1 and "p declares 120 min" in w[0] and "at most 10 min" in w[0]
    assert v.timeout_warnings(hist[:2] + [big]) == []  # fewer than 3 samples
