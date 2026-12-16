from tests.support.harness_path import use_harness

use_harness()
import omni_engagement_probe as p  # noqa: E402


def test_counter_above_zero_is_engaged_zero_is_missing_unless_the_gate_is_closed():
    v = p.verdicts(
        {"kv_precision": 3, "gc_policy": 0},
        {"pre_nax_device": False},
        ["kv_precision", "gc_policy", "wired_limit_generation", "sdpa_chunk_pre_nax"],
    )
    assert v["kv_precision"]["state"] == "engaged"
    assert v["gc_policy"]["state"] == "missing"
    # SPEC-49: the wired hold is universal, so the cell is never gated by model size — a zero
    # counter is missing, not gated
    assert v["wired_limit_generation"]["state"] == "missing"
    assert v["sdpa_chunk_pre_nax"]["state"] == "gated"


def test_an_open_gate_with_a_zero_counter_is_missing():
    v = p.verdicts({}, {}, ["wired_limit_generation"])
    assert v["wired_limit_generation"]["state"] == "missing"
