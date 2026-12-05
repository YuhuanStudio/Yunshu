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


def test_routed_cost_scales_only_the_expert_dispatches():
    """The Flash-Next roofline read 590 % because every expert's bytes were counted; a round reads rows x top-k of n_experts."""
    ls = lines("1000000000\t0\t1\t0:1000000000", "100000000\t0\t1\t1:100000000")
    names = ["custom_kernel_qa_expert_gateup_abc", "custom_kernel_qa_hc_up_row_abc"]
    f = cost.routed_fraction(512, 10, 2)
    assert f == pytest.approx(20 / 512)
    r = cost.routed_cost(names, ls, f)
    assert r["expert_bytes"] == 1_000_000_000 and r["routed_bytes"] == int(1e9 * f)
    # the dense dispatch keeps its bytes
    assert r["bytes"] == int(1e9 * f) + 100_000_000
    assert r["predicted_us"] < cost.round_cost(names, ls)["predicted_us"]
    # capped at all; unknown shape = no scaling
    assert cost.routed_fraction(8, 2, 8) == 1.0 and cost.routed_fraction(0, 2, 1) == 1.0
