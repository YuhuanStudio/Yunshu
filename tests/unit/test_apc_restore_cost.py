from yunshu_engine.apc_restore_cost import MediaRestoreCost


def test_a_restore_must_beat_recomputing_its_prefix():
    cost = MediaRestoreCost()
    assert cost.worth(10_000_000, 96, 31)  # no device observations yet
    cost.observe(108, 0, 0.06)
    cost.observe(
        108, 107, 0.5
    )  # a slow restore: launch and merge above the prefix work
    assert not cost.worth(10_000_000, 96, 31)
    assert cost.worth(10_000_000, 107, 1)
    assert cost.worth(
        3 << 30, 32716, 39
    )  # 32716 tokens of work is 18 s, 3 GiB copy 0.08 s plus 0.5 s
    assert not cost.worth(1000 << 30, 32716, 39)


def test_a_short_media_prompt_keeps_its_reuse_after_one_short_miss():
    """B-508: the latency of an uncached short prompt was added to every restore, so a prefix shorter than that prompt
    was never restored again."""
    cost = MediaRestoreCost()
    cost.observe(192, 0, 0.2)  # a short media miss
    cost.observe(192, 191, 0.02)  # its one-token revisit
    assert cost.worth(20 << 20, 160, 30)
    assert cost.worth(20 << 20, 96, 30)


def test_invalid_observations_are_ignored_and_the_newest_sample_counts():
    cost = MediaRestoreCost()
    for tokens, seconds in [(0, 1), (10, 0), (10, -1), (10, float("nan"))]:
        cost.observe(tokens, 0, seconds)
    assert cost.token_s == 0
    cost.observe(108, 0, 0.06)
    cost.observe(32768, 0, 12)
    assert cost.token_s == 12 / 32768
