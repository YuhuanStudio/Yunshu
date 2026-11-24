"""The full-suite skip budget (tests/unit/conftest.py): an MLX-less run must not pass for a gate, an M3 run may not skip more than the budget."""

from pathlib import Path

from tests.unit import conftest as cf


def test_a_full_run_over_budget_on_a_host_with_mlx_fails():
    msg, fail = cf.skip_budget_verdict(19000, 458, True, 457)
    assert fail and "EXCEEDED" in msg


def test_a_full_run_at_or_under_budget_passes_and_asks_to_lower_it():
    assert cf.skip_budget_verdict(19000, 457, True, 457) == (None, False)
    msg, fail = cf.skip_budget_verdict(19000, 300, True, 457)
    assert not fail and "lower" in msg


def test_an_mlx_less_full_run_is_flagged_as_not_a_gate():
    msg, fail = cf.skip_budget_verdict(19000, 4000, False, 457)
    assert not fail and "NOT a valid gate run" in msg


def test_a_selection_is_never_judged():
    assert cf.skip_budget_verdict(120, 100, True, 457) == (None, False)


def test_the_budget_file_is_one_integer():
    n = int((Path(cf.__file__).parent / "skip_budget.txt").read_text().split()[0])
    assert 0 < n < 2000
