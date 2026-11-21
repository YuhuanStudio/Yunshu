"""M31 noise floor: pooled ABBA profiles give per-kernel A-vs-B deltas and fail closed on unfinished ops."""

import pytest

from yunshu_verify.refequiv import perop_noise as pn


def prof(k1, k2, unfinished=0):
    return {
        "decode": {
            "unfinished": unfinished,
            "gpu_us": k1 + k2,
            "by_kernel": {"big": {"gpu_us": k1}, "tiny": {"gpu_us": k2}},
        }
    }


def run(vals):
    return {"trees": ["A", "B", "B", "A"], "profiles": [prof(*v) for v in vals]}


def test_abba_pools_by_tree_and_reports_delta_and_floor():
    r = run([(100, 0.5), (102, 0.5), (102, 0.5), (100, 0.5)])
    res = pn.floor([r], share_pct=1.0)
    assert (res["n_a"], res["n_b"]) == (2, 2)
    assert [k["kernel"] for k in res["kernels"]] == ["big"]  # tiny is below 1 % share
    assert res["kernels"][0]["delta_pct"] == pytest.approx(2.0)
    assert res["total_delta_pct"] == pytest.approx(1.99, abs=0.02)


def test_unfinished_ops_and_wrong_tree_count_fail_closed():
    with pytest.raises(ValueError, match="unfinished"):
        pn.floor([run([(1, 1, 3), (1, 1), (1, 1), (1, 1)])])
    with pytest.raises(ValueError, match="two trees"):
        pn.floor([{"trees": ["A"], "profiles": [prof(1, 1)]}])
