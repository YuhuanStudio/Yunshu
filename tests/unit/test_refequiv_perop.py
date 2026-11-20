"""M31: per-op GPU time from command-buffer records (pure parts)."""

import pytest

from yunshu_verify.refequiv import perop

TRACE = "qmv\t1,1,1\t1,1,1\tG\t1\t2\t0\nsdpa\t1,1,1\t1,1,1\tG\t1\t2\t0\nqmv\t1,1,1\t1,1,1\tG\t1\t2\t0\nrope\t1,1,1\t1,1,1\tG\t1\t2\t0\n"


def test_per_op_attributes_each_buffer_to_its_kernels():
    cbs = "0\t1\t0.0\t10.0\n1\t2\t12.0\t15.0\n2\t4\t16.0\t24.0\n"  # the last buffer holds qmv and rope: split evenly
    r = perop.per_op(TRACE, cbs)
    assert r["cbs"] == 3 and r["unfinished"] == 0 and r["gpu_us"] == 21.0
    assert (
        r["by_kernel"]["qmv"] == {"ops": 2, "gpu_us": 14.0}
        and r["by_kernel"]["sdpa"]["gpu_us"] == 3.0
        and r["by_kernel"]["rope"]["gpu_us"] == 4.0
    )
    assert r["top"][0][0] == "qmv"


def test_an_unfinished_buffer_is_counted_never_dropped_silently():
    r = perop.per_op(TRACE, "0\t1\t0.0\t10.0\n1\t2\t-1\t-1\n")
    assert r["unfinished"] == 1 and r["gpu_us"] == 10.0


def test_malformed_cb_line_fails_closed():
    with pytest.raises(ValueError):
        perop.parse_cbs("1\t2\t3\n")


def test_diff_ranks_the_kernel_that_moved_most_and_prices_a_missing_side_as_zero():
    base = perop.per_op(TRACE, "0\t1\t0\t10\n1\t2\t10\t14\n")
    cand = perop.per_op(TRACE, "0\t1\t0\t6\n3\t4\t6\t9\n")
    d = perop.diff(base, cand)
    assert d[0]["kernel"] == "qmv" and d[0]["delta_us"] == -4.0
    assert {r["kernel"]: r["delta_us"] for r in d}["rope"] == 3.0 and {
        r["kernel"]: r["delta_us"] for r in d
    }["sdpa"] == -4.0


def test_profile_tree_passes_one_op_per_buffer_and_quits():
    got = {}

    class W:
        def __init__(self, tree, model, mode, ctx, log, extra_env=None):
            got["env"] = extra_env
            self.ready = {f"{w}_trace": TRACE for w in ("decode", "prefill")} | {
                f"{w}_cbs": "0\t1\t0\t5\n" for w in ("decode", "prefill")
            }

        def quit(self):
            got["quit"] = True

    import tempfile
    from pathlib import Path

    out = perop.profile_tree("t", "m", "mtp", 1024, Path(tempfile.mkdtemp()), spawn=W)
    assert (
        got["env"] == {"MLX_MAX_OPS_PER_BUFFER": "1"}
        and got["quit"]
        and out["decode"]["gpu_us"] == 5.0
    )


def test_diff_flags_only_moves_beyond_the_aa_floor_or_a_changed_launch_count():
    mk = lambda us, ops: {"by_kernel": {"k": {"ops": ops, "gpu_us": us}}}  # noqa: E731
    assert perop.diff(mk(10000.0, 5), mk(10300.0, 5))[0]["real"] is False  # 3 % < 5 %
    assert perop.diff(mk(10000.0, 5), mk(10600.0, 5))[0]["real"] is True
    assert perop.diff(mk(100.0, 5), mk(100.0, 6))[0]["real"] is True
