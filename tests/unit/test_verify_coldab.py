"""The cold-reference verdict: it holds only when session-cold and nonce-cold match process-cold in time and tokens."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "python"))

from yunshu_verify import coldab  # noqa: E402


def s(proc, sess, nonce, *, toks=("a", "b"), cached=0):
    def r(t, tk=toks, c=0):
        return {"ttft_s": t, "decode_tps": 30.0, "tokens": list(tk), "cached": c}

    return {
        "load_s": 5.0,
        "process": r(proc),
        "session": r(sess, toks, cached),
        "nonce": r(nonce),
    }


def test_matching_samples_hold():
    v = coldab.verdict([s(2.0, 2.02, 1.99), s(2.1, 2.08, 2.1), s(2.05, 2.04, 2.06)])
    assert v["holds"], v["problems"]


def test_a_slower_first_request_in_a_fresh_process_breaks_the_claim():
    v = coldab.verdict([s(3.0, 2.0, 2.0), s(3.1, 2.0, 2.0), s(3.05, 2.0, 2.0)])
    assert not v["holds"] and any("session TTFT" in p for p in v["problems"])


def test_different_tokens_break_the_claim():
    a = s(2.0, 2.0, 2.0)
    a["session"]["tokens"] = ["a", "X"]
    assert any("tokens differ" in p for p in coldab.verdict([a])["problems"])


def test_a_session_request_that_hit_a_cache_is_not_cold():
    v = coldab.verdict([s(2.0, 2.0, 2.0, cached=64)])
    assert any("not cold" in p for p in v["problems"])


def test_noise_widens_the_band():
    v = coldab.verdict([s(2.0, 2.3, 2.0), s(2.8, 2.3, 2.5), s(2.4, 2.3, 2.4)])
    assert v["holds"], v[
        "problems"
    ]  # process samples spread 0.8 s: a 0.1 s median gap is noise
