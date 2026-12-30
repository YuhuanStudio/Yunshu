"""A p1/p0 job must not be starved for hours by a stream of fresh p1 jobs."""

import importlib.util
import sys
import time
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "gpuq", Path(__file__).resolve().parents[2] / "scripts" / "dev" / "gpuq.py"
)
sys.path.insert(0, str(Path(spec.origin).parent))
gpuq = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gpuq)


def job(jid, age_s, prio, owner, **kw):
    return {
        "id": jid,
        "state": "pending",
        "priority": prio,
        "submitted": time.time() - age_s,
        "label": jid,
        "cwd": "/x",
        "env": {"GPUQ_OWNER": owner},
        "timeout_s": 1560.0,
        **kw,
    }


def test_lines_take_turns_however_many_jobs_one_has_queued():
    now = time.time()
    ran_b = job(
        "rb",
        9000,
        1,
        "b",
        state="done",
        started=now - 5,
        ended=now - 1,
        timeout_s=300.0,
    )
    ran_a = job(
        "ra",
        9000,
        1,
        "a",
        state="done",
        started=now - 2,
        ended=now - 1,
        timeout_s=300.0,
    )
    old = job("old", 5000, 1, "a")
    stream = [job(f"f{i}", 3000, 1, "b") for i in range(3)]
    jobs = [ran_b, ran_a, old, *stream]
    # b was served longer ago; once one of its jobs ran it is a's turn, though b still has two waiting
    first = gpuq._pick(jobs)
    assert first["id"] == "f0"
    first.update(state="done", started=now, ended=now)
    assert gpuq._pick(jobs)["id"] == "old"


def test_short_jobs_go_first_until_a_long_one_has_waited_long_enough():
    short = job("short", 10, 1, "b", timeout_s=300.0)
    long = job("long", 3600, 1, "a")
    assert gpuq._pick([long, short])["id"] == "short"
    long["submitted"] = time.time() - gpuq.gpuq_policy.LONG_AS_SHORT_S - 1
    assert gpuq._pick([long, short])["id"] == "long"


def test_a_verdict_job_goes_before_both():
    short = job("short", 10, 1, "b", timeout_s=300.0)
    check = job("merge", 10, 1, "a", gate=True)
    assert gpuq._pick([short, check])["id"] == "merge"


def test_waiting_never_lifts_a_declared_priority():
    age = gpuq.gpuq_policy.AGE_S
    assert gpuq._eff_priority(job("gate0", 3000, 0, "c")) == 0
    assert gpuq._eff_priority(job("old", 50 * age, 1, "a"), None, 5) == 1
    assert (
        gpuq._eff_priority(job("capped", 50 * age, 1, "a", priority_cap=1), None, 3)
        == 1
    )


def test_aged_p4_never_ties_or_beats_a_fresh_p6():
    """2026-11-28: a p4 that waited 60 min reached eff p6, tied a fresh p6 and won by age; also not a fresh p5."""
    age = gpuq.gpuq_policy.AGE_S
    # inside AGE_STARVE_S; the bounded share is tested below
    for waited in (age + 1, 2 * age, 3 * age):
        old4 = job("old4", waited, 4, "a")
        assert gpuq._pick([old4, job("p6", 5, 6, "b")])["id"] == "p6"
        assert gpuq._pick([old4, job("p5", 5, 5, "b")])["id"] == "p5"
        assert (
            gpuq._pick([old4, job("p6", 5, 6, "b"), job("p5", 5, 5, "c")])["id"] == "p6"
        )


def test_same_priority_old_job_still_wins_by_age():
    age = gpuq.gpuq_policy.AGE_S
    assert (
        gpuq._pick([job("old", 3 * age, 3, "a"), job("new", 5, 3, "b")])["id"] == "old"
    )


def test_1127_saturated_p1_queue_does_not_park_later_p4_gates():
    """2026-11-27: 55 early p1 agentbench jobs (aged for hours) beat ~10 later p4 gates because every job aged to the top."""
    pol = gpuq.gpuq_policy
    # waited past the starvation share is covered below; here they are old but inside AGE_STARVE_S
    old = [job(f"ab{i}", pol.AGE_STARVE_S - 600 - i, 1, "bench") for i in range(55)]
    p4 = [job(f"g{i}", 600 + i, 4, "gate") for i in range(10)]
    assert gpuq._pick([*old, *p4])["id"].startswith("g")
    assert gpuq._eff_priority(old[0], None, 4) == 1


def test_1127_old_p1_still_runs_within_the_bound():
    """The bounded share: after AGE_STARVE_S one old p1 is admitted per lane per window, then the p4 stream resumes."""
    pol = gpuq.gpuq_policy
    now = time.time()
    old = job("old", pol.AGE_STARVE_S + 60, 1, "bench")
    stream = [job(f"g{i}", 10 + i, 4, "gate") for i in range(5)]
    assert gpuq._pick([old, *stream])["id"] == "old"
    assert old.get("aged_admit")
    old2 = job("old2", pol.AGE_STARVE_S + 30, 1, "bench")
    done = dict(old, state="done", started=now - 100, ended=now - 10)
    assert gpuq._pick([done, old2, *stream])["id"].startswith("g")  # window not over
    done["ended"] = now - pol.AGE_STARVE_WINDOW_S - 5
    done["started"] = done["ended"] - 100
    assert gpuq._pick([done, old2, *stream])["id"] == "old2"
    young = job("young", pol.AGE_STARVE_S - 600, 1, "bench")
    assert gpuq._pick([young, *stream])["id"].startswith("g")


def test_status_shows_effective_priority():
    import gpuq_views

    j = job("aged", 3 * gpuq.gpuq_policy.AGE_S, 1, "a")
    top = job("top", 1, 3, "b")
    wt = gpuq.gpuq_policy._waiting_top([j, top])
    # waiting never lifts a priority
    assert gpuq_views.prio_note(j, time.time(), wt) == ""
    assert gpuq_views.prio_note(top, time.time(), wt) == ""


def test_starved_p0_can_pass_fresh_p2_but_same_effective_priority_gate_wins():
    """Intentional bounded inversion in _pick, not in _eff_priority."""
    pol = gpuq.gpuq_policy
    for old_gate, fresh_gate, winner in (
        (False, False, "old"),
        (False, True, "fresh"),
        (True, False, "old"),
        (True, True, "old"),
    ):
        old = job("old", pol.AGE_STARVE_S + 60, 0, "a", gate=old_gate)
        fresh = job("fresh", 1, 2, "b", gate=fresh_gate)
        assert gpuq._eff_priority(old, None, 2) == 0
        assert gpuq._pick([old, fresh])["id"] == winner
    # Once its bounded share is spent, even the old gate waits behind p2.
    done = dict(
        old,
        state="done",
        started=time.time() - 2,
        ended=time.time() - 1,
        aged_admit=True,
    )
    old2 = job("old2", pol.AGE_STARVE_S + 30, 0, "a", gate=True)
    assert gpuq._pick([done, old2, fresh])["id"] == "fresh"
