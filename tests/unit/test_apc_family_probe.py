import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import apc_family_probe as p  # noqa: E402


def test_a_hit_that_reproduces_the_cold_reply_is_ok():
    r = p.judge(
        {"text": "a", "cached_tokens": 0},
        {"text": "a", "cached_tokens": 1500},
        {"text": "b", "cached_tokens": 1500},
        True,
    )
    assert r["ok"] and r["eligible"]


def test_no_backend_or_no_hit_or_a_different_reply_is_not_ok():
    cold = {"text": "a", "cached_tokens": 0}
    hit = {"text": "a", "cached_tokens": 10}
    assert not p.judge(cold, hit, hit, False)["ok"]
    assert not p.judge(cold, {"text": "a", "cached_tokens": 0}, hit, True)["eligible"]
    assert not p.judge(cold, {"text": "z", "cached_tokens": 10}, hit, True)["ok"]
    assert not p.judge(cold, hit, {"text": "b", "cached_tokens": 0}, True)["eligible"]
