"""One scheduling policy: the runners and the gateway's queue position ask POLICY and PRESENCE."""

import itertools
import random

import pytest

from yunshu_engine.serving.work_scheduler import POLICY, Presence


def _old_ahead(prio, arrived, o_prio, o_arrived):
    return o_prio > prio or (o_prio == prio and o_arrived <= arrived)


def test_background_starts_only_without_interactive_work():
    assert POLICY.may_start(0, True, 0.0, 5.0) and POLICY.may_start(0, False, 0.0, 5.0)
    assert not POLICY.may_start(-1, True, 9.0, 5.0)
    assert POLICY.may_start(-1, False, 9.0, 5.0)


def test_a_new_background_turn_waits_out_the_quiet_time():
    presence = Presence()
    assert presence.quiet_s() == float("inf")  # nobody has come yet
    presence.spoke()
    assert presence.quiet_s() < 1.0
    assert not POLICY.may_start(-1, False, presence.quiet_s(), 5.0)
    assert POLICY.may_start(-1, False, presence.quiet_s(), 0.0)
    # waited long enough: the next gap, however short, but never beside a request
    assert POLICY.may_start(-1, False, 0.0, 5.0, waited_s=180.0)
    assert not POLICY.may_start(-1, True, 0.0, 5.0, waited_s=999.0)


@pytest.mark.parametrize(
    "traffic",
    [
        "every 4 s",  # hours of one request every four seconds, each a second long
        "agent loop",  # tool calls: 0.05 to 5 s between a reply and the next request
    ],
)
def test_no_background_turn_waits_more_than_four_minutes(traffic):
    r = random.Random(1)
    busy, t = [], 0.0
    while t < 6 * 3600:
        length = 1.0 if traffic == "every 4 s" else r.uniform(0.5, 20.0)
        busy.append((t, t + length))
        t += 4.0 if traffic == "every 4 s" else length + r.choice((0.05, 0.3, 0.5, 5.0))
    worst, queued, i, now = 0.0, 0.0, 0, 0.0
    while now < 6 * 3600:
        while i + 1 < len(busy) and busy[i + 1][0] <= now:
            i += 1
        present = busy[i][0] <= now < busy[i][1]
        quiet = now - busy[i][1] if not present else 0.0
        if POLICY.may_start(-1, present, max(quiet, 0.0), 5.0, now - queued):
            worst, queued = max(worst, now - queued), now
        now += 0.02
    assert max(worst, now - queued) <= 240.0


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
