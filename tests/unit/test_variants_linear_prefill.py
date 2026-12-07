"""The Variants line reports linear.prefill as engaged for Flash-Next too (its NAX engagement is the split-prefill label)."""

from yunshu_engine.serving_kernels import linear_prefill_engaged


def test_the_27b_key_engages_it():
    assert linear_prefill_engaged({"nax_prefill": "nax-v3"}, None) is True


def test_flash_next_engages_it_through_its_split_label():
    # failed before: only the 27B key was read
    assert linear_prefill_engaged({}, "split64-fn-stockmm") is True


def test_neither_is_a_fallback():
    assert linear_prefill_engaged({}, None) is False
    assert linear_prefill_engaged({"nax_prefill": None}, "") is False
