"""Long-speed infra: the budget of a 128K run is sized above a 32K run (PM-SPEED-LONG-INFRA)."""

from yunshu_verify import pairedspeed as ps


def test_plan_long_budget_grows_with_the_long_target():
    big = ps.plan_long([131072], False)
    mid = ps.plan_long([32768], False)
    assert mid and big["budget_s"] > mid["budget_s"]
    assert big["block_s"] > mid["block_s"]
