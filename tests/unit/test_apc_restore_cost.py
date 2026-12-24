import pytest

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


@pytest.mark.parametrize("quick", [0.02, 0.03, 0.05])
def test_one_slow_restore_does_not_stop_short_prefixes_for_good(quick):
    """H99 B2: a slow repeat was the whole estimate, refused restores send no new sample, and short media chats lost
    their reuse again."""
    cost = MediaRestoreCost()
    cost.observe(192, 0, 0.2)
    cost.observe(192, 191, 1.2)  # one slow repeat
    decisions = [cost.worth(20 << 20, 160, 30) for _ in range(8)]
    assert any(decisions), "a refused restore is measured again now and then"
    cost.observe(190, 160, quick)  # that restore, with a longer suffix than one token
    assert all(cost.worth(20 << 20, 160, 30) for _ in range(20))
    cost.observe(192, 191, 1.2)  # another slow one among quick ones changes nothing
    assert all(cost.worth(20 << 20, 160, 30) for _ in range(20))


def test_a_copy_that_costs_more_than_the_prefix_is_never_tried():
    cost = MediaRestoreCost()
    cost.observe(108, 0, 0.06)
    assert not any(cost.worth(1000 << 30, 32716, 39) for _ in range(40))


def test_the_disk_reload_is_not_part_of_the_launch():
    pytest.importorskip("mlx.core")
    from types import SimpleNamespace

    from yunshu_engine.batch_runner import BatchRunner

    cost = MediaRestoreCost()
    runner = SimpleNamespace(
        apc_manager=SimpleNamespace(media_restore_cost=cost), _active_jobs=lambda: 0
    )
    stats = SimpleNamespace(
        cached_tokens=107, t_first=2.0, t_admit=1.0, cache_reload_ms=900.0
    )
    job = SimpleNamespace(
        priority=0, stats=stats, ids=list(range(108)), prompt_kwargs={}, contended=False
    )
    BatchRunner._observe_prefill(runner, job)
    assert cost.revisit_s == pytest.approx(0.1)
