"""One scheduling policy: the runners and the gateway's queue position ask POLICY and PRESENCE."""

import itertools

from yunshu_engine.serving.work_scheduler import POLICY, Presence


def _old_ahead(prio, arrived, o_prio, o_arrived):
    return o_prio > prio or (o_prio == prio and o_arrived <= arrived)


def test_background_starts_only_without_interactive_work():
    assert POLICY.may_start(0, True) and POLICY.may_start(0, False)
    assert not POLICY.may_start(-1, True) and POLICY.may_start(-1, False)


def test_interactive_present_counts_a_preparing_call():
    assert POLICY.interactive_present([], preparing=True)
    assert not POLICY.interactive_present([-1, -1])
    assert POLICY.interactive_present([-1, 0])


def test_is_ahead_matches_old_queue_order():
    cases = itertools.product((-1, 0, 2), (1.0, 2.0), (-1, 0, 2), (1.0, 2.0))
    for prio, arrived, o_prio, o_arrived in cases:
        assert POLICY.is_ahead(prio, arrived, o_prio, o_arrived) == _old_ahead(
            prio, arrived, o_prio, o_arrived
        )


def test_background_is_negative_priority_only():
    assert POLICY.is_background(-1) and not POLICY.is_background(0)
    assert POLICY.class_of(-1) == "background" and POLICY.class_of(0) == "interactive"


def test_presence_counts_requests_and_asks_the_runners():
    import gc

    class Runner:
        busy = held = False

        def interactive_work(self):
            return self.busy

        def memory_wanted(self):
            return self.held

    presence = Presence()
    with presence.enter() as first:
        second = presence.enter()
        first.leave()
        first.leave()  # leaving twice counts once
        assert presence.interactive_present()
        second.leave()
        assert not presence.interactive_present()
    assert not presence.interactive_present()
    runner = Runner()
    presence.add_runner(runner)
    assert not presence.interactive_present() and not presence.memory_wanted()
    runner.busy = runner.held = True
    assert presence.interactive_present() and presence.memory_wanted()
    del runner
    gc.collect()
    assert not presence.interactive_present()


def test_no_other_module_spells_the_priority_rule():
    import pathlib
    import re

    root = pathlib.Path(__file__).resolve().parents[2] / "python"
    pat = re.compile(r"priority\s*(>=|<)\s*0|\bAGING_S\b")
    hits = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if p.name != "work_scheduler.py" and pat.search(p.read_text())
    ]
    assert hits == []
