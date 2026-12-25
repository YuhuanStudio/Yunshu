"""A prompt that diverges from a recent one checkpoints the shared head for later sessions."""

import mlx.core as mx
import pytest

from tests.support.apc_manager_support import _coordinator, _mgr


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def _ids(session, n=400, shared=200):
    return list(range(shared)) + [10_000 + session] * (n - shared)


def test_second_session_checkpoints_the_shared_head():
    manager = _mgr(prefill_alignment=64)
    c = _coordinator(manager)
    first = c.checkpoint_lengths(_ids(1), set())
    assert 192 not in first  # nothing to diverge from yet
    second = c.checkpoint_lengths(_ids(2), set())
    assert 192 in second  # lcp 200 aligned down to 192
    # every call of one request agrees (the runner asks more than once)
    assert c.checkpoint_lengths(_ids(2), set(), begin=False) == second


def test_next_turn_of_the_same_conversation_is_not_a_divergence():
    manager = _mgr(prefill_alignment=64)
    c = _coordinator(manager)
    base = _ids(1)
    c.checkpoint_lengths(base, set())
    follow = base + list(range(500, 700))
    assert manager.divergence_point(follow) == 0


def test_next_turn_resumes_from_the_servers_own_prompt_end_checkpoint():
    # The tail of turn k is not one of turn k+1's declared breakpoints; the explicit-plan lookup used to
    # ignore it, so a conversation whose last block carried no marker stayed at its first checkpoint.
    from mlx_vlm.models.cache import ArraysCache

    manager = _mgr(prefill_alignment=64)
    c = _coordinator(manager)
    first = list(range(300))
    policy = {
        "points": [(128, 300), (256, 300)],
        "writes": [(128, 300), (256, 300)],
        "lookup_points": [128, 256],
        "tail": 256,
        "written": 0,
    }
    c.set_request(first, policy)
    c.checkpoint_lengths(first, set())
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    for n in (128, 256):
        assert c.store_checkpoint(first[:n], [rec])
    second = first + list(range(1000, 1200))
    policy2 = {
        "points": [(128, 300), (448, 300)],
        "writes": [(128, 300), (448, 300)],
        "lookup_points": [128, 448],
        "tail": 448,
        "written": 0,
    }
    c.set_request(second, policy2)
    got = c.lookup(
        second,
        extra_hash=0,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )
    assert got is not None and got["prefix_len"] == 256


def test_memo_is_not_shared_by_prompts_that_differ_only_in_the_middle():
    manager = _mgr(prefill_alignment=64)
    base = list(range(400))
    assert manager.divergence_point(base) == 0
    early = base[:150] + [9001] + base[151:]  # same length, first/last 64 tokens
    late = base[:300] + [9002] + base[301:]
    assert manager.divergence_point(early) == 128
    assert manager.divergence_point(late) == 256


def test_explicit_lookup_rejects_an_undeclared_checkpoint_before_restoring_it(
    monkeypatch,
):
    from mlx_vlm.models.cache import ArraysCache

    manager = _mgr(prefill_alignment=64)
    c = _coordinator(manager)
    first = list(range(300))
    policy = {"points": [(128, 300), (256, 300)], "writes": [(128, 300), (256, 300)]}
    policy["lookup_points"] = [128, 256]
    c.set_request(first, policy)
    c.checkpoint_lengths(first, set())
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    assert c.store_checkpoint(first[:128], [rec])
    assert manager.store_exact_cache(first[:192], [rec])  # aligned, undeclared
    second = first + list(range(1000, 1200))
    # 192 is stored but this request does not declare it: only 128 may be restored
    c.set_request(
        second,
        {
            "points": [(128, 300), (256, 300)],
            "writes": [(128, 300), (256, 300)],
            "lookup_points": [128, 256],
        },
    )
    restored = []
    real = manager.lookup_exact_cache

    def spy(*a, **kw):
        cache, n = real(*a, **kw)
        restored.append(n)  # a nonzero n is a full restore
        return cache, n

    monkeypatch.setattr(manager, "lookup_exact_cache", spy)
    got = c.lookup(
        second,
        extra_hash=0,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )
    assert got is not None and got["prefix_len"] == 128
    assert restored == [128]


def test_a_prompt_that_is_not_to_be_stored_is_answered_and_not_remembered():
    """``X-Yunshu-Cache-Store: off``: none of its ids stay, and it pushes no other prompt out of the eight kept."""
    manager = _mgr(prefill_alignment=64)
    kept, side = _coordinator(manager), _coordinator(manager)
    kept.keep_prompt, side.keep_prompt = True, False

    def recent():
        return [p.tolist() for p in manager.__dict__["_recent_prompts"]]

    kept.checkpoint_lengths(_ids(1), set())
    for i in range(9):
        side.checkpoint_lengths([50_000 + i] * 300, set())
        side.checkpoint_lengths([50_000 + i] * 300, set(), begin=False)
    assert recent() == [_ids(1)]
    plan = side.checkpoint_lengths(_ids(2), set())
    assert 192 in plan, "the answer is the same"
    assert recent() == [_ids(1)]
    assert kept.checkpoint_lengths(_ids(2), set()) == plan  # sent again, now to stay
    assert recent() == [_ids(1), _ids(2)]
    kept.checkpoint_lengths(_ids(2), set())
    assert len(recent()) == 2
