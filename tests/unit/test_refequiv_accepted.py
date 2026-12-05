"""Accepted refequiv trace changes: a listed pair with the listed kernels and no slower host time is ACCEPTED, anything else stays FAIL."""

from yunshu_verify.refequiv import accepted

ENTRY = {
    "base": "7e2d01d",
    "cand": "61c5e5c",
    "model": "27b-oq4e-mtp",
    "modes": ["mtp"],
    "kernels": "^CV2ISigmoid",
    "reason": "fused",
}


def result(**kw):
    res = {
        "status": "FAIL",
        "mode": "mtp",
        "model": "/models/Qwen3.8-27B-oQ4e-mtp",
        "base_tree": "b",
        "cand_tree": "c",
        "host_us_per_round": {"verdict": "faster"},
        "dispatch_trace": {
            "decode": {
                "equal": False,
                "count_base": 5,
                "count_cand": 5,
                "only_base": {"CV2ISigmoidX": 64, "device": "m5"},
                "only_cand": {"CV2ISigmoidY": 64},
            },
            "prefill": {"equal": True, "count_base": 3, "count_cand": 3},
        },
    }
    res.update(kw)
    return res


def resolve(tree):
    return {"b": "7e2d01d16aaa", "c": "61c5e5c2fbbb"}.get(tree)


def test_a_listed_pair_with_the_listed_kernels_is_accepted_with_its_reason():
    r = accepted.apply(result(), [ENTRY], resolve)
    assert r["status"] == "ACCEPTED" and r["accepted_reason"] == "fused"


def test_anything_else_stays_fail():
    for kw in (
        {"mode": "dflash"},  # mode not listed
        {"model": "/models/gemma"},  # other checkpoint
        {"host_us_per_round": {"verdict": "slower"}},
        {"base_tree": "other"},  # pair not listed
    ):
        assert accepted.apply(result(**kw), [ENTRY], resolve)["status"] == "FAIL", kw
    other_kernel = result()
    other_kernel["dispatch_trace"]["decode"]["only_cand"] = {"SomethingElse": 1}
    assert accepted.apply(other_kernel, [ENTRY], resolve)["status"] == "FAIL"
    counts = result()
    counts["dispatch_trace"]["decode"]["count_cand"] = 6
    assert accepted.apply(counts, [ENTRY], resolve)["status"] == "FAIL"
    assert accepted.apply(result(status="PASS"), [ENTRY], resolve)["status"] == "PASS"


def test_the_shipped_list_parses_and_every_entry_has_its_keys():
    for e in accepted.load():
        assert {"base", "cand", "model", "modes", "kernels", "reason"} <= set(e)
