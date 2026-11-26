"""One scheduling policy: the gateway wait, the runner's slice filter and the queue order all ask POLICY.

The reference functions below are the rules as they were spelled inline in three places before
(admission.defer_auxiliary, BatchRunner._drive_slice_body, x_yunshu.queue_snapshot); the policy must agree on
every recorded decision."""

import itertools

from yunshu_engine.serving.work_scheduler import AGING_S, POLICY


def _old_runner_filter(priority, waited, primary):
    return priority >= 0 or not primary or waited >= AGING_S


def _old_gateway_waits(info_priority, others, waited):
    """True when the old loop kept waiting (an interactive peer exists and nothing aged)."""
    return any(p >= 0 for p in others) and not waited >= AGING_S


def _old_ahead(prio, arrived, o_prio, o_arrived):
    return o_prio > prio or (o_prio == prio and o_arrived <= arrived)


def test_may_start_matches_old_runner_filter_on_every_case():
    for prio, waited, primary in itertools.product(
        (-1, 0, 1, 3), (0.0, 1.0, AGING_S - 1e-9, AGING_S, AGING_S + 5), (False, True)
    ):
        assert POLICY.may_start(prio, waited, primary) == _old_runner_filter(
            prio, waited, primary
        )


def test_gateway_wait_matches_old_loop_for_auxiliary_requests():
    peers = [[], [-1], [-1, -1], [0], [-1, 0], [2, -1]]
    for others, waited in itertools.product(peers, (0.0, 3.0, AGING_S, 99.0)):
        waits = not POLICY.may_start(-1, waited, POLICY.interactive_present(others))
        assert waits == _old_gateway_waits(-1, others, waited)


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


def test_auxiliary_is_negative_priority_only():
    assert POLICY.is_auxiliary(-1) and not POLICY.is_auxiliary(0)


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
