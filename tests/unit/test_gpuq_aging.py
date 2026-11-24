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


def test_old_p1_beats_fresh_p1_stream_of_other_owner():
    now = time.time()
    ran = job(
        "r", 9000, 1, "b", state="done", started=now - 5, ended=now - 1, timeout_s=300.0
    )
    old = job("old", 5000, 1, "a")
    ran2 = job(
        "r2",
        9000,
        1,
        "a",
        state="done",
        started=now - 2,
        ended=now - 1,
        timeout_s=300.0,
    )
    fresh = [job(f"f{i}", 10, 1, "b") for i in range(3)]
    # owner a ran most recently, so round-robin alone would keep "old" behind b's stream
    assert gpuq._pick([ran, ran2, old, *fresh])["id"] == "old"


def test_old_p0_ties_p1_instead_of_waiting_forever():
    assert gpuq._eff_priority(job("gate0", 3000, 0, "c")) == 1
    assert gpuq._eff_priority(job("fresh", 10, 1, "d")) == 1
    assert gpuq._eff_priority(job("young", 10, 0, "c")) == 0


def test_p1_outranks_newly_arriving_p3_after_two_steps():
    """A p1 behind a steady stream of fresh p3 jobs loses until it has aged to p3, then wins on submit time."""
    age = gpuq.gpuq_policy.AGE_S
    now = time.time()
    p1 = job("p1", 0, 1, "a")
    winners = []
    for k in range(0, 11):  # elapsed 0 .. 2.5 * AGE_S in quarter-AGE_S steps
        elapsed = k * age / 4
        p1["submitted"] = now - elapsed - 1
        arrivals = [
            dict(job(f"p3-{k}-{i}", 0, 3, "b"), submitted=now - 1 + i * 0.001)
            for i in range(3)
        ]
        winners.append((elapsed, gpuq._pick([p1, *arrivals], None)["id"]))
    assert all(w.startswith("p3") for e, w in winners if e < 2 * age)
    assert [w for e, w in winners if e >= 2 * age] == ["p1"] * 3


def test_aging_climbs_to_waiting_top_not_past_it():
    age = gpuq.gpuq_policy.AGE_S
    waiting = job("p0", 100 * age, 0, "a")
    assert gpuq._eff_priority(waiting, None, 2) == 2
    assert gpuq._eff_priority(waiting, None, 0) == 0


def test_lead_cap_is_a_hard_ceiling_for_aging():
    age = gpuq.gpuq_policy.AGE_S
    capped = job("capped", 50 * age, 1, "a", priority_cap=1)
    fresh_p2 = job("p2", 1, 2, "b")
    assert gpuq._eff_priority(capped, None, 2) == 1
    assert gpuq._eff_priority(capped, None, 3) == 1
    assert gpuq._pick([capped, fresh_p2])["id"] == "p2"
    capped0 = job("capped0", 50 * age, 0, "a", priority_cap=0)
    assert gpuq._eff_priority(capped0, None, 5) == 0


def test_uncapped_p1_is_not_bounded_without_a_ceiling():
    age = gpuq.gpuq_policy.AGE_S
    assert gpuq._eff_priority(job("p1", 3 * age, 1, "a")) == 4
