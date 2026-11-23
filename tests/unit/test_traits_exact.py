"""The Clef joint head is defined on the qwen3_5 backbone only: a variant sharing the prefix is refused."""

from yunshu_engine.arch import registry


def test_joint_head_is_exact_match():
    assert registry.traits_exact("qwen3_5").joint_head
    assert not registry.traits_exact("qwen3_5_moe").joint_head
    assert not registry.traits_exact("qwen3_5_text").joint_head
    assert not registry.traits_exact(None).joint_head
