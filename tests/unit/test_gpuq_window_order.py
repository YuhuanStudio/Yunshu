"""What an open speed window runs first: the WINDOW_FIRST list, then new work, then the backlog. Simulated with the real admission
function; production is a stand-in that says whether it is off."""

import importlib
import json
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
    module.t = [NOW]
    monkeypatch.setattr(module.clock, "now", lambda: module.t[0])
    module.paths.jobs.mkdir(parents=True, exist_ok=True)
    module.off = [True]
    return module


def add(q, jid, prio, wait, **kw):
    job = {
        "id": jid,
        "label": jid,
        "state": "pending",
        "submitted": q.t[0] - wait,
        "priority": prio,
        "timeout_s": 3600,
        "mem_gb": 10,
        "cwd": "/x",
        "env": {"GPUQ_OWNER": kw.pop("owner", "line")},
        "device": "m5",
        "cmd": ["true"],
        **kw,
    }
    q._write(q.paths.jobs / f"{jid}.json", job)
    return jid


def raised(q, jid):
    """What speed_window.sh does to each job of its list."""
    assert q._reprioritize(q.paths.jobs / f"{jid}.json", 9)
    return jid


def gate(q, free=1000.0):
    g = q.ServingGate(fetch=lambda *a, **k: False)
    g.configure({"urls": ["http://prod"], "idle_start_s": 0, "reserve_gb": 16})
    g.poll(NOW - 10 * H)
    g.fetch_off = lambda url, key: q.off[0]
    q.free = [free]
    pol = q.gpuq_policy
    pol._blocker.__defaults__ = (lambda: q.free[0], True)
    return g


@pytest.fixture(autouse=True)
def _blocker_defaults(q):
    before = q.gpuq_policy._blocker.__defaults__
    yield
    q.gpuq_policy._blocker.__defaults__ = before


def jobs(q):
    q.gpuq_jobs._JOBS_CACHE["t"] = q.gpuq_jobs._JOBS_CACHE["t_full"] = 0.0
    return q._jobs()


def run_window(q, g, n=20, minutes=5, between=None):
    """The order in which the window runs its jobs, one after the other."""
    order = []
    for k in range(n):
        if between:
            between(k)
        job = q._admit(jobs(q), g)
        if job is None:
            break
        order.append(job["id"])
        path = q.paths.jobs / f"{job['id']}.json"
        start = q.t[0]
        assert q.gpuq_policy._claim(
            job, "m5"
        )  # the record as the daemon writes it at the start
        q.t[0] += minutes * 60
        q._patch_job(path, state="done", rc=0, started=start, ended=q.t[0])
        q.t[0] += 1
    return order


def test_todays_window(q):
    """12-23 10:55: 3 quality jobs of the day before and 2 new p0 jobs in the window's list, 2 jobs in WINDOW_FIRST that were
    submitted after it opened, 1 new p0 job outside every list, and a p-3 job that is no part of the window."""
    old = [add(q, f"quality-{k}", -3, 17 * H - k) for k in range(3)]
    new = [add(q, "l-http", 0, 300), add(q, "r2-cells", 0, 200)]
    late = add(q, "just-submitted", 0, 5)
    low = add(q, "s83-low", -3, 16 * H)
    for jid in old + new:
        raised(q, jid)
    add(q, "deploy-b", 0, 2)
    add(q, "deploy-a", -1, 1)
    (q.paths.root / "WINDOW_FIRST").write_text("\ndeploy-a\ndeploy-b  # gate\n")
    order = run_window(q, gate(q))
    assert order[:2] == ["deploy-a", "deploy-b"]
    assert set(order[2:5]) == {*new, late}
    assert order[5:8] == old
    assert order[8:] in ([], [low])  # not raised: it has no claim on the window


def test_a_line_added_while_the_window_is_open_counts_at_the_next_job(q):
    for k in range(4):
        raised(q, add(q, f"old-{k}", -3, 17 * H - k))
    wanted = add(q, "wanted", -3, 60)
    first = q.paths.root / "WINDOW_FIRST"

    def between(k):
        if k == 1:
            first.write_text(wanted + "\n")

    order = run_window(q, gate(q), between=between)
    assert order[:3] == ["old-0", "wanted", "old-1"]


def test_the_list_may_live_elsewhere_and_unknown_ids_do_not_matter(q, tmp_path):
    listed = tmp_path / "lead" / "first"
    listed.parent.mkdir()
    listed.write_text("gone-1\nb\n")
    raised(q, add(q, "a", 0, 100))
    raised(q, add(q, "b", -3, 50))
    g = gate(q)
    g.cfg["window_first"] = str(listed)
    assert run_window(q, g) == ["b", "a"]


def test_outside_a_window_the_list_changes_nothing(q):
    q.off[0] = False
    add(q, "low", -1, 3 * H)
    add(q, "p2", 2, 60)
    (q.paths.root / "WINDOW_FIRST").write_text("low\n")
    assert q._admit(jobs(q), gate(q))["id"] == "p2"


def test_the_head_waits_a_moment_for_memory_then_smaller_work_runs(q):
    big = raised(q, add(q, "big", 0, 60, mem_gb=70))
    raised(q, add(q, "small", -3, 17 * H, mem_gb=8))
    (q.paths.root / "WINDOW_FIRST").write_text(big + "\n")
    g = gate(q, free=40.0)
    assert q._admit(jobs(q), g) is None  # production's memory is still coming back
    q.t[0] += q.gpuq_policy.MEM_HOLD_MAX_S + 1
    assert q._admit(jobs(q), g)["id"] == "small"
    q.free[0] = 110.0
    assert q._admit(jobs(q), g)["id"] == "big"


def test_new_work_keeps_its_own_priority_and_the_owners_take_turns(q):
    for jid, prio, owner in (
        ("a1", 0, "A"),
        ("a2", 0, "A"),
        ("b1", 0, "B"),
        ("urgent", 3, "A"),
    ):
        raised(q, add(q, jid, prio, 600, owner=owner))
    order = run_window(q, gate(q))
    assert order[0] == "urgent" and order[1] == "b1"
    assert set(order[2:]) == {"a1", "a2"}


def test_a_raise_remembers_the_owners_priority_and_a_new_priority_replaces_it(q):
    path = q.paths.jobs / f"{add(q, 'j', -3, 60)}.json"
    read = lambda: json.loads(path.read_text())  # noqa: E731
    q._reprioritize(path, 9)
    q._reprioritize(path, 10)
    assert (read()["priority"], read()["own_priority"]) == (10, -3)
    q._reprioritize(path, 1)
    assert (read()["priority"], read()["own_priority"]) == (1, 1)


def test_a_damaged_list_costs_its_line_only(q, capfd):
    raised(q, add(q, "a", 0, 100))
    raised(q, add(q, "b", -3, 50))
    first = q.paths.root / "WINDOW_FIRST"
    first.write_bytes(b"\xff\xfe\x00oops\nb\nb\ntypo-1\n")
    g = gate(q)
    assert run_window(q, g) == ["b", "a"]
    assert capfd.readouterr().err.count("not UTF-8") == 1  # said once
    q.gpuq_views.status()
    line = next(x for x in capfd.readouterr().out.splitlines() if "WINDOW_FIRST" in x)
    assert "typo-1" in line and " b" not in line.split(":")[1]


def test_listed_twice_the_first_place_counts(q):
    (q.paths.root / "WINDOW_FIRST").write_text("a\nb\na\n")
    assert q.gpuq_policy.window_first({}) == ["a", "b"]


def test_every_fourth_pick_is_from_the_backlog(q):
    """New work arrives before every pick; the old jobs still run, the oldest first."""
    for k in range(3):
        raised(q, add(q, f"old-{k}", 0, (20 - k) * H))
    (q.paths.root / "WINDOW_FIRST").write_text("listed\n")
    order = run_window(
        q, gate(q), n=12, between=lambda k: raised(q, add(q, f"new-{k:02}", 0, 1))
    )
    assert [i for i, j in enumerate(order) if j.startswith("old")] == [3, 7, 11]
    assert [order[i] for i in (3, 7, 11)] == ["old-0", "old-1", "old-2"]


def test_a_listed_job_that_never_fits_waits_once_not_before_every_pick(q):
    add(q, "huge", 0, 60, mem_gb=300, mem_requested_gb=300)
    for k in range(3):
        raised(q, add(q, f"n{k}", 0, 100 - k, mem_gb=8))
    (q.paths.root / "WINDOW_FIRST").write_text("huge\n")
    g = gate(q, free=100.0)
    assert q._admit(jobs(q), g) is None
    q.t[0] += q.gpuq_policy.MEM_HOLD_MAX_S + 1
    assert run_window(q, g) == ["n0", "n1", "n2"]


def run_beside_a_pending_long_job(q, monkeypatch, jid):
    """Run ``jid`` the way the daemon does while a raised one-hour job waits; its final record."""
    monkeypatch.setattr(q, "POLL_S", 0.05)
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 1000.0)
    g = gate(q)
    q._run_one(q._read(q.paths.jobs / f"{jid}.json"), q.paths.jobs / f"{jid}.json", g)
    return q._read(q.paths.jobs / f"{jid}.json")


@pytest.mark.parametrize("in_window", [True, False])
def test_a_job_the_window_chose_is_not_stopped_for_the_next_one(
    q, monkeypatch, in_window
):
    """Review H70 F1: the backlog turn started a p-3 job and the preemption rule ended it 3 s later for the p9 job behind it."""
    q.paths.logs.mkdir(parents=True, exist_ok=True)
    add(q, "old", -3, 17 * H, cwd="/", cmd=["/bin/sleep", "1"])
    raised(q, add(q, "long", 0, 60))
    if in_window:
        (q.paths.root / "WINDOW_FIRST").write_text("old\n")
        job = q._admit(jobs(q), gate(q))
        assert job["id"] == "old" and q.gpuq_policy._claim(job, "m5")
    else:
        q.off[0] = False
        job = q._read(q.paths.jobs / "old.json")
        assert q.gpuq_policy._claim(job, "m5")
    done = run_beside_a_pending_long_job(q, monkeypatch, "old")
    if in_window:
        assert done["state"] == "done" and not done.get("requeued_as")
    else:  # beside production the rule stays as it was
        assert done["state"] == "cancelled" and done["requeued_as"]


def test_a_waiting_parent_the_window_chose_still_yields_to_its_child(q, monkeypatch):
    add(q, "par", -3, 60, state="running", window_group=2, cmd=["yv", "quality"])
    add(q, "kid", -3, 30, env={q.gpuq_policy.PARENT_ENV: "par"})
    ran = []
    monkeypatch.setattr(q, "_execute", lambda job, *a, **k: ran.append(job["id"]))
    monkeypatch.setattr(q.gpuq_policy, "free_memory_gb", lambda: 1000.0)
    pauser = q.Pauser(q._read(q.paths.jobs / "par.json"), q.paths.jobs / "par.json")
    monkeypatch.setattr(pauser, "_signal", lambda sig: None)
    assert q._priority_step(pauser, gate(q), q.t[0]) and ran == ["kid"]


def test_the_list_opens_no_window_of_its_own(q):
    """12-24: a listed p-3 job of two days before ran ahead of every waiting p0 job while production was down."""
    q.gpuq_jobs._JOBS_CACHE["t"] = q.gpuq_jobs._JOBS_CACHE["t_full"] = 0.0
    jobs = [
        {"id": "low", "state": "pending", "priority": -3, "submitted": 0.0},
        {"id": "new", "state": "pending", "priority": 0, "submitted": 1.0},
    ]
    off = type("Gate", (), {"production_off": lambda self, now: True})()
    q.gpuq_policy._mark_window(jobs, off, 100.0, ["low"])
    assert not jobs[0]["in_window"]
    jobs.append({"id": "w", "state": "running", "priority": 9, "submitted": 2.0})
    q.gpuq_policy._mark_window(jobs, off, 100.0, ["low"])
    assert jobs[0]["in_window"]
