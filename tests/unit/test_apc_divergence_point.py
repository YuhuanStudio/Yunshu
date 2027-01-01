"""A prompt that diverges from a recent one checkpoints the shared head for later sessions."""

import mlx.core as mx
import pytest

from tests.support.apc_manager_support import _coordinator, _mgr
from yunshu_engine.blocks.span import AtomGrid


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


def _asked(c, prompt, turns, keep=True):
    """One request as Claude Code's, with a mark on the system text and one at the end: every turn may be looked up, only the
    marks and the prompt's end are stored. Returns what it took from the cache."""
    from mlx_vlm.models.cache import ArraysCache

    tail = (len(prompt) - 1) // 64 * 64
    places = sorted({128, *(n // 64 * 64 for n in turns), tail})
    policy = {
        "points": [(n, 300) for n in places],
        "writes": [(128, 300), (tail, 300)],
        "lookup_points": places,
        "tail": tail,
        "written": 0,
    }
    c.keep_prompt = keep
    c.set_request(prompt, policy)
    got = c.lookup(
        prompt,
        extra_hash=0,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )
    hit = got["prefix_len"] if got else 0
    rec = ArraysCache(1)
    rec.cache = [mx.ones((1, 2, 3))]
    for n in c.checkpoint_lengths(prompt, set()):
        if n > hit and not c.store_declines(n):
            assert c.store_checkpoint(prompt[:n], [rec])
    # the reply's own cache, stored when it ends, thins the earlier checkpoints of this conversation
    c.store_decode_tail([*prompt, 5, 6, 7], [rec])
    c.release_request(prompt, policy)
    return hit


TALK = list(range(1000, 9000))
ASK = [7] * 200


def _judged(c, others=0):
    hits, reach = [], []
    for step in range(5):
        end = 2000 + 300 * step
        turns = range(500, end + 1, 300)
        reach.append(end)
        hits.append(_asked(c, TALK[:end] + ASK, [*turns, end]))
        for k in range(others):  # another conversation in between
            other = [20_000 + k] * (1500 + 200 * step)
            _asked(c, other, [])
    return hits, reach


LAYERS = {  # split-invariant (Qwen3.5) and on the grid only (Qwen4, Flash-Next)
    "invariant": {"prefill_alignment": 64},
    "grid": {"prefill_stride": 2048, "prefill_grid": AtomGrid(64, 1 << 60, 64)},
}


@pytest.mark.parametrize("layer", LAYERS)
@pytest.mark.parametrize("others", [0, 2])
def test_a_question_put_behind_a_growing_conversation_reads_it_once(others, layer):
    """Claude Code asks for a judgement in JSON after every step: the conversation so far and one closing instruction, with
    cache marks. Each parts from the last one in front of the instruction, where nothing was kept: 40,000 tokens were
    read again each time (12-31, production)."""
    hits, reach = _judged(_coordinator(_mgr(**LAYERS[layer])), others)
    assert hits[0] == 0
    # the second finds where it parts from the first; from the third on only what is new is read
    for step in (2, 3, 4):
        assert hits[step] == reach[step - 2] // 64 * 64, hits


def test_the_next_turn_with_marks_resumes_at_the_last_ones_end():
    c = _coordinator(_mgr(prefill_alignment=64))
    first = list(range(1000, 3000))
    assert _asked(c, first, [1000]) == 0
    assert _asked(c, first + [5, 6, 7] + list(range(9000, 9300)), [1000]) >= 1984


def test_a_prompt_that_is_not_to_be_kept_is_not_remembered_by_its_lookup():
    manager = _mgr(prefill_alignment=64)
    c = _coordinator(manager)
    c.keep_prompt = False
    prompt = TALK[:2000]
    policy = {"points": [(128, 300)], "writes": [(128, 300)], "lookup_points": [128]}
    c.set_request(prompt, policy)
    c.lookup(
        prompt,
        extra_hash=0,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )
    assert not manager.__dict__.get("_recent_prompts")


def test_the_place_of_parting_is_one_for_a_request_however_many_come_between():
    manager = _mgr(prefill_alignment=64)
    c = _coordinator(manager)
    c.checkpoint_lengths(TALK[:2000] + ASK, set())
    prompt = TALK[:2300] + ASK
    policy = {"points": [(128, 300)], "writes": [(128, 300)], "lookup_points": [128]}
    c.set_request(prompt, policy)
    planned = c.checkpoint_lengths(prompt, set())
    assert 1984 in planned and not c.store_declines(1984)
    for k in range(20):
        manager.divergence_point([30_000 + k] * 500)
    assert c.checkpoint_lengths(prompt, set(), begin=False) == planned
    assert not c.store_declines(1984)


def test_a_plan_that_stores_nothing_gets_no_place_of_parting():
    c = _coordinator(_mgr(prefill_alignment=64))
    c.checkpoint_lengths(TALK[:2000] + ASK, set())
    prompt = TALK[:2300] + ASK
    c.set_request(
        prompt, {"points": [(128, 300)], "writes": [], "lookup_points": [128]}
    )
    assert 1984 not in c.checkpoint_lengths(prompt, set()) and c.store_declines(1984)


@pytest.mark.parametrize("layer", LAYERS)
def test_server_owned_points_still_obey_salt_and_media_restore_gates(layer):
    from tests.support.apc_manager_support import _cache

    manager = _mgr(**LAYERS[layer])
    c = _coordinator(manager)
    manager.divergence_point(list(range(400)))
    prompt = list(range(200)) + [10_000] * 200
    points = [(128, 300), (384, 300)]
    policy = {"points": points, "writes": points, "lookup_points": [128, 384]}
    c.set_request(prompt, policy)
    assert 192 in c.checkpoint_lengths(prompt, set())
    assert c.store_checkpoint(prompt[:192], _cache(192), extra_hash=7)
    c.release_request(prompt, policy)

    def take(salt, text_only, mgr=manager):
        reader = _coordinator(mgr)
        reader.set_request(prompt, dict(policy))
        return reader.lookup(
            prompt,
            extra_hash=salt,
            safe_lookup_min=0,
            suffix_is_text_only=text_only,
            prefix_has_media=lambda _: False,
        )

    assert take(8, lambda _: True) is None
    assert take(7, lambda n: n >= 256) is None
    assert take(7, lambda _: True, _mgr(**LAYERS[layer])) is None
    hit = take(7, lambda _: True)
    assert hit is not None and hit["prefix_len"] == 192
    assert mx.array_equal(
        hit["warm_cache"][1].keys[..., :192, :], _cache(192)[1].keys[..., :192, :]
    )
