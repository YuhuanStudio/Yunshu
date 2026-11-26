"""The base-tree control process must dispatch what the base process did, or a trace FAIL is not attributable to the candidate."""

from __future__ import annotations

from tests.support.refequiv_runner_support import FakeWorker
from yunshu_verify.refequiv import runner


def _run(tmp_path, per_spawn):
    n = []

    def spawn(tree, model, mode, ctx, log):
        kw = per_spawn[len(n)]
        w = FakeWorker(tree, model, mode, ctx, log, seed=len(n) + 3, **kw)
        n.append(tree)
        return w

    return runner.measure(
        "base", "cand", "m", "mtp", reps=12, outdir=tmp_path, spawn=spawn
    )


def test_a_trace_difference_that_the_base_control_shares_is_inconclusive_not_fail(
    tmp_path,
):
    # spawn order: base, cand, base2 (the control). The candidate has an extra dispatch AND so does the control process of the base tree.
    r = _run(tmp_path, [{}, {"extra": ["qmm"]}, {"extra": ["qmm"]}])
    assert r["control_trace"]["equal"] is False and "decode" in r["control_trace"]
    assert (
        r["status"] == "INCONCLUSIVE" and "nondeterministic" in r["inconclusive_reason"]
    )
    assert (tmp_path / "mtp-base2-decode.trace").exists() and (
        tmp_path / "mtp-cand-decode.trace"
    ).exists()


def test_a_real_difference_with_a_steady_control_still_fails(tmp_path):
    r = _run(tmp_path, [{}, {"extra": ["qmm"]}, {}])
    assert r["control_trace"]["equal"] is True and r["status"] == "FAIL"


def test_identical_trees_pass_and_keep_the_raw_traces(tmp_path):
    r = _run(tmp_path, [{}, {}, {}])
    assert r["status"] == "PASS" and r["control_trace"] == {"equal": True}
