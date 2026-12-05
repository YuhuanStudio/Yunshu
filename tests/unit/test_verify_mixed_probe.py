from yunshu_verify import mixed


def _r(**k):
    d = {"chat_errors": [], "rerank_errors": [], "ttft_s": 0.1}
    d.update(k)
    return d


def test_failures_fail_closed():
    base = {
        "runs": {"alone": [_r()], "mixed": [_r()]},
        "verdicts_after_alone": {"admit": 5, "hold": 0, "refuse": 0},
        "verdicts_after_mixed": {"admit": 30, "hold": 0, "refuse": 0},
    }
    assert mixed.failures(base) == []
    assert mixed.failures(
        {
            **base,
            "runs": {"alone": [_r()], "mixed": [_r(rerank_errors=["rerank -> 503"])]},
        }
    )
    assert mixed.failures(
        {**base, "verdicts_after_mixed": {"admit": 30, "hold": 0, "refuse": 1}}
    )
    assert mixed.failures(
        {**base, "verdicts_after_mixed": {"admit": 6, "hold": 0, "refuse": 0}}
    )
    assert mixed.failures(
        {**base, "runs": {"alone": [_r(ttft_s=None)], "mixed": [_r()]}}
    )
    # a tree without the counters is judged on errors alone
    assert (
        mixed.failures(
            {
                "runs": base["runs"],
                "verdicts_after_alone": None,
                "verdicts_after_mixed": None,
            }
        )
        == []
    )


def test_missing_verdict_counters_fail_when_required():
    runs = {"alone": [_r()], "mixed": [_r()]}
    res = {"runs": runs, "verdicts_after_alone": None, "verdicts_after_mixed": None}
    assert mixed.failures(res) == []
    assert mixed.failures(res, require_verdicts=True)
