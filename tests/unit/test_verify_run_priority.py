"""A rerun / later job of an ab run is submitted at the run's CURRENT queue priority, not the --priority it was started with."""

from __future__ import annotations

from types import SimpleNamespace

from yunshu_verify import abrun
from yunshu_verify.gpuq import InfraError


class Gq:
    def __init__(self, prios):
        self.prios = prios

    def resolve(self, jid):
        if jid not in self.prios:
            raise InfraError("job file unreadable")
        return SimpleNamespace(d={"priority": self.prios[jid]})


def runner(state, gq, started=2):
    rn = abrun.Runner.__new__(abrun.Runner)
    rn.state, rn.gq, rn.a = state, gq, SimpleNamespace(priority=started)
    return rn


def test_rerun_inherits_a_lead_reprioritization():
    state = {"jobs": {"a0.a1": {"job": "j1"}, "a1.a1": {"job": "j2"}}}
    # the lead moved the run to p0
    assert runner(state, Gq({"j1": 2, "j2": 0})).run_priority() == 0


def test_start_priority_when_nothing_is_in_the_queue_yet():
    assert runner({"jobs": {}}, Gq({})).run_priority() == 2
    # unreadable job file: the started priority
    assert runner({"jobs": {"k": {"job": "gone"}}}, Gq({})).run_priority() == 2
    # skips the unreadable newest
    assert (
        runner(
            {"jobs": {"k": {"job": "j"}, "z": {"job": "gone"}}}, Gq({"j": 1})
        ).run_priority()
        == 1
    )
