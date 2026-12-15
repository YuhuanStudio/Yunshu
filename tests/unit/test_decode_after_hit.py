import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "research"))
import decode_after_hit as d  # noqa: E402


def test_decode_tps_counts_tokens_after_the_first_chunk():
    assert d.decode_tps(101, 10.0, 12.0) == 50.0
    assert d.decode_tps(1, 10.0, 12.0) is None
    assert d.decode_tps(50, None, 12.0) is None
    assert d.decode_tps(50, 12.0, 12.0) is None


def test_a_hit_must_come_from_the_named_tier_and_cover_the_prompt():
    ok = {
        "status": 200,
        "cached_tokens": 95,
        "prompt_tokens": 100,
        "cache_tier": "ssd",
    }
    assert d.hit_ok(ok, "ssd") and not d.hit_ok(ok, "ram")
    assert not d.hit_ok({**ok, "cached_tokens": 50}, "ssd")
    assert not d.hit_ok({**ok, "status": None}, "ssd")
