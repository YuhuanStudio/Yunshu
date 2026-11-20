"""M25: the deterministic cost model of a captured round (pure)."""

import pytest

from yunshu_verify.refequiv import cost


def lines(*rows):
    return cost.parse_bytes("\n".join(rows) + "\n")


def test_parse_and_price_a_round():
    ls = lines(
        "100000000\t16\t2\t0:60000000,1:40000000", "200000000\t0\t1\t2:200000000"
    )
    c = cost.round_cost(["qmv", "sdpa"], ls)
    assert (
        c["dispatches"] == 2
        and c["bytes"] == 300_000_000
        and c["bytes_unique"] == 300_000_000
    )
    assert c["predicted_us"] == pytest.approx(3e8 / 540e3, rel=1e-3) and set(
        c["by_kernel"]
    ) == {"qmv", "sdpa"}


def test_a_shared_allocation_counts_once_in_the_working_set_but_each_time_in_traffic():
    ls = lines("100\t0\t1\t0:100", "100\t0\t1\t0:100")
    c = cost.round_cost(["a", "a"], ls)
    assert c["bytes"] == 200 and c["bytes_unique"] == 100
    assert (
        c["predicted_us"] == 2 * cost.FLOOR_US
    )  # tiny dispatches hit the launch floor


def test_a_malformed_or_misaligned_dump_fails_closed():
    with pytest.raises(ValueError):
        cost.parse_bytes("1\t2\t3\n")
    with pytest.raises(ValueError):
        cost.round_cost(["a"], lines("1\t0\t0\t", "1\t0\t0\t"))


def test_decision_moves_only_with_the_prediction():
    base = {"predicted_us": 1000.0, "bytes": 10}
    assert (
        cost.compare_costs(base, {"predicted_us": 1003.0, "bytes": 10}, False)[
            "wall_pairs"
        ]
        is False
    )
    assert (
        cost.compare_costs(base, {"predicted_us": 1020.0, "bytes": 12}, False)[
            "wall_pairs"
        ]
        is True
    )
    assert (
        cost.compare_costs(base, {"predicted_us": 1000.0, "bytes": 10}, True)[
            "wall_pairs"
        ]
        is True
    )  # a changed kernel name is never priced
