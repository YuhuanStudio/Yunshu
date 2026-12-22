"""A restore uses a prefix computed at the same forward boundary as a miss."""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _coordinator, _mgr  # noqa: E402


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def lookup(coordinator, ids):
    return coordinator.lookup(
        ids,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )


def test_split_grid_does_not_store_every_split(monkeypatch):
    manager = _mgr(prefill_stride=64, prefill_boundary_tokens=(121,))
    coordinator = _coordinator(manager)
    ids = list(range(200))
    assert coordinator.checkpoint_lengths(ids, set()) == [64, 122, 128, 192, 199]
    calls = []
    monkeypatch.setattr(manager, "store_exact_cache", lambda *a, **kw: calls.append(a))
    cache = _cache(64)
    assert not coordinator.store_checkpoint(ids[:64], cache)
    assert calls == []
    assert coordinator.store_checkpoint(ids[:199], cache) is False  # mock returns None
    assert len(calls) == 1


def test_changed_prompt_serves_the_longest_full_prefix():
    """The lead's 15:1x rules supersede the noncanonical guard for FULL-PREFIX entries: "a
    lookup should serve the longest stored boundary <= the mismatch, and an exact full-prefix
    tip must win" (prod 12:37:59 — a RAM-resident full-prefix tip lost to an older on-grid
    entry). The grid still governs trimmed/partial restores (test_apc_lookup_selection covers
    the off-grid trim fallback); a full-prefix entry is an exact restore."""
    manager = _mgr(prefill_stride=64)
    ids = list(range(512))
    manager.store_exact_cache(ids[:320], _cache(320), extra_hash=7)
    manager.store_exact_cache(ids[:350], _cache(350), extra_hash=7)
    hit = lookup(_coordinator(manager), ids + [999])
    assert hit["prefix_len"] == 350


def test_thinking_tag_frontier_stays_reusable_across_turns():
    manager = _mgr(prefill_stride=64, prefill_boundary_tokens=(349,))
    ids = list(range(512))
    manager.store_exact_cache(ids[:350], _cache(350), extra_hash=7)
    hit = lookup(_coordinator(manager), ids + [999])
    assert hit["prefix_len"] == 350


def test_exact_revisit_accepts_its_original_guard():
    manager = _mgr(prefill_stride=64)
    ids = list(range(351))
    manager.store_exact_cache(ids[:350], _cache(350), extra_hash=7)
    assert lookup(_coordinator(manager), ids)["prefix_len"] == 350


def test_no_eligible_checkpoint_is_a_miss():
    """The miss semantics survive the lead's rules: when NOTHING stored is a prefix of the
    prompt (the checkpoint diverges inside itself), there is no boundary at or below the
    mismatch to serve."""
    manager = _mgr(prefill_stride=64)
    ids = list(range(512))
    diverged = [999] * 350  # shares nothing with the prompt: no prefix, no boundary
    manager.store_exact_cache(diverged, _cache(350), extra_hash=7)
    assert lookup(_coordinator(manager), ids + [999]) is None


def test_eviction_cannot_fall_back_to_an_arbitrary_guard(monkeypatch):
    manager = _mgr(prefill_stride=64)
    ids = list(range(512))
    manager.store_exact_cache(ids[:320], _cache(320), extra_hash=7)
    manager.store_exact_cache(ids[:300], _cache(300), extra_hash=7)
    choose = manager._canonical_bounds

    def evict(*args):
        n, ram = choose(*args)
        for key, entry in list(manager._exact_cache.items()):
            if len(entry.token_ids) == n:
                del manager._exact_cache[key]
        return n, ram

    monkeypatch.setattr(manager, "_canonical_bounds", evict)
    assert lookup(_coordinator(manager), ids + [999]) is None


def test_disk_metadata_skips_noncanonical_frontiers():
    from types import SimpleNamespace

    manager = _mgr(prefill_stride=64)
    bounds = []

    def find(tokens, *, max_prefix_tokens, min_prefix_tokens, **kw):
        bounds.append((max_prefix_tokens, min_prefix_tokens))
        n = next(
            (n for n in (350, 320) if min_prefix_tokens < n <= max_prefix_tokens), 0
        )
        return (n, n) if n else None

    manager.disk = SimpleNamespace(find_exact_prefix=find)
    policy = (id(manager), 64, 512, 0, frozenset(), 0)
    # (the boundary chosen, the RAM-only boundary: nothing is resident here, so 0)
    assert manager._canonical_bounds(tuple(range(513)), 7, 512, 0, policy) == (320, 0)
    assert bounds == [(512, 0), (320, 0)]


def test_media_keeps_its_existing_boundary_policy():
    manager = _mgr(prefill_stride=64)
    coordinator = _coordinator(manager)
    ids = list(range(200))
    assert coordinator.checkpoint_lengths(ids, {121}) == [199]


def test_user_quoted_thinking_tags_do_not_split_prefill():
    manager = _mgr(
        prefill_stride=64,
        prefill_boundary_tokens=(777, 778),
        prefill_assistant_header=(900, 74455),
        prefill_message_end=901,
    )
    ids = [900, 846, 777, 778, 901, 900, 74455, 777, 10, 778, 901]
    assert manager.semantic_boundaries(ids) == {8, 10}


def test_turn_boundary_marks_the_end_of_prior_assistant_turns_only():
    # user turn, assistant turn (ended), user turn, assistant generation prompt (open)
    ids = [900, 846, 5, 901, 900, 74455, 6, 901, 900, 846, 7, 901, 900, 74455, 8]
    on = _mgr(
        prefill_stride=64,
        prefill_assistant_header=(900, 74455),
        prefill_message_end=901,
        prefill_turn_boundary=True,
    )
    off = _mgr(
        prefill_stride=64,
        prefill_assistant_header=(900, 74455),
        prefill_message_end=901,
    )
    assert on.semantic_boundaries(ids) == {
        8
    }  # the user header after the assistant turn
    assert off.semantic_boundaries(ids) == set()
    # a single-turn prompt (no prior assistant turn) gets no extra boundary
    assert on.semantic_boundaries([900, 846, 5, 901, 900, 74455, 8]) == set()
    # a user turn ending is not an assistant turn ending
    assert on.semantic_boundaries([900, 846, 5, 901, 900, 846, 7, 901]) == set()


def _two_turn_ids():
    history = (
        [900, 846]
        + list(range(10, 70))
        + [901]
        + [900, 74455]
        + list(range(100, 150))
        + [901]
    )
    boundary = len(history)  # the next turn's header index
    follow_up = history + [900, 846] + list(range(200, 230)) + [901, 900, 74455]
    return history, boundary, follow_up


def _turn_mgr(on):
    return _mgr(
        prefill_stride=64,
        prefill_assistant_header=(900, 74455),
        prefill_message_end=901,
        prefill_turn_boundary=on,
    )


def test_turn_boundary_is_a_cold_forward_split_and_the_rehearsal_final():
    history, boundary, follow_up = _two_turn_ids()
    on, off = _turn_mgr(True), _turn_mgr(False)
    # the follow-up's cold prefill splits at the end of the earlier assistant turn
    assert boundary in _coordinator(on).checkpoint_lengths(follow_up, set())
    assert boundary not in _coordinator(off).checkpoint_lengths(follow_up, set())
    # the rehearsal request ends at the header: its stored checkpoint (len - guard) is that boundary
    rehearsal = history + [900]
    assert _coordinator(on).checkpoint_lengths(rehearsal, set())[-1] == boundary
    # a single-turn prompt is split exactly as without the option
    single = history[: boundary - 51] + [900, 74455] + list(range(300, 340))
    assert _coordinator(on).checkpoint_lengths(single, set()) == _coordinator(
        off
    ).checkpoint_lengths(single, set())


def test_restore_at_the_turn_boundary_is_an_allowed_lookup(monkeypatch):
    history, boundary, follow_up = _two_turn_ids()
    on, off = _turn_mgr(True), _turn_mgr(False)
    for m, want in ((on, True), (off, False)):
        policy = (
            id(m),
            64,
            len(follow_up) - 1,
            0,
            frozenset(m.semantic_boundaries(follow_up)),
        )
        assert (boundary in policy[4]) is want


def test_split_invariant_checkpoints_are_always_absolute_64_aligned():
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    manager.head_marker = (90, 91)
    ids = list(range(100)) + [90, 91] + list(range(100, 300))
    points = _coordinator(manager).checkpoint_lengths(ids, set())
    assert points and all(n % 64 == 0 for n in points)
    assert manager.head_boundary(ids) == 64
    assert max(points) == (len(ids) - 1) // 64 * 64


def test_split_invariant_lookup_accepts_rehearsed_subatom_but_not_unaligned():
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    ids = list(range(1024))
    manager.store_exact_cache(ids[:640], _cache(640), extra_hash=7)
    manager.store_exact_cache(ids[:700], _cache(700), extra_hash=7)
    assert lookup(_coordinator(manager), ids)["prefix_len"] == 640


def test_split_media_checkpoint_also_ends_at_a_complete_block():
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    assert _coordinator(manager).checkpoint_lengths(list(range(200)), {121}) == [192]


def test_split_manager_rejects_incomplete_recurrence_states():
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    assert not manager.store_exact_cache(list(range(700)), _cache(700), extra_hash=7)
    assert not manager._exact_cache


def test_split_invariant_interval_checkpoint_before_an_image_stays_aligned():
    """cc_image turn 2 (agentcensus 1022): the interval checkpoint moved back to the start
    of an image span was left unaligned, and the next prefill refused to resume there."""
    manager = _mgr(prefill_alignment=64)
    image = 4242
    ids = list(range(100, 4190)) + [image] * 200 + list(range(5000, 5600))
    assert 4096 < 4090 + 200  # the 4096 interval point falls inside the image span
    points = _coordinator(manager).checkpoint_lengths(ids, {image})
    assert points and all(n % 64 == 0 for n in points)
    for n in points:  # and none cuts the image span
        assert not (ids[n - 1] == image and ids[n] == image)


def test_reply_cache_is_stored_off_the_grid_and_found_first():
    """YUNSHU_NEXT_TURN_PREFILL=decode (user 2026-11-02): the finished reply's cache (prompt +
    reply, any length) is the follow-up's prefix, so turn 2 prefills only its new tokens."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)
    ids = list(range(1300))
    manager.store_exact_cache(ids[:640], _cache(640), extra_hash=7)
    assert coordinator.store_decode_tail(ids[:1206], _cache(1206), extra_hash=7)
    hit = lookup(coordinator, ids)
    assert hit["prefix_len"] == 1206
    # a different conversation still takes the aligned checkpoint
    other = ids[:700] + [9999] * 600
    assert lookup(coordinator, other)["prefix_len"] == 640


def test_reply_cache_is_found_on_the_checkpoint_policy_path_too():
    """A 32K follow-up carries a checkpoint plan (``request`` returns a policy) and skipped
    the reply cache: 30720 of 33303 cached instead of 33279 (gapboard 2026-11-02)."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)
    assert coordinator.is_checkpoint
    ids = list(range(1300))
    manager.store_exact_cache(ids[:640], _cache(640), extra_hash=7)
    assert coordinator.store_decode_tail(ids[:1206], _cache(1206), extra_hash=7)
    coordinator.set_request(ids, {"points": [(640, 1)], "written": 0})
    assert lookup(coordinator, ids)["prefix_len"] == 1206


def test_standing_reply_cache_resumes_in_place_once(monkeypatch):
    """TensorFold's standing slot: the follow-up takes the live reply cache itself (no store
    copy, no restore copy), and it is taken only once. Another prompt does not take it: the
    buffers go to the restore pool, where a finished reply's buffers went before it was held."""
    from yunshu_engine.kernels import buffer_cache

    pooled = []
    monkeypatch.setattr(buffer_cache, "offer_restore_buffers", pooled.append)
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)
    ids = list(range(1300))
    rows = _cache(1206)
    coordinator.offer_standing(ids[:1206], rows, extra_hash=7)
    hit = lookup(coordinator, ids)
    assert hit["prefix_len"] == 1206 and hit["warm_cache"] is rows and hit["standing"]
    assert coordinator.take_standing() is None and pooled == []

    coordinator.offer_standing(ids[:1206], rows, extra_hash=7)
    other = ids[:700] + [9999] * 600
    miss = lookup(coordinator, other)
    assert miss is None or miss["warm_cache"] is not rows
    assert pooled == [rows] and coordinator.take_standing() is None


def _plain(n):
    from mlx_vlm.models.cache import KVCache

    kv = KVCache()
    kv.update_and_fetch(mx.ones((1, 1, n, 4)), mx.ones((1, 1, n, 4)))
    mx.eval(kv.keys, kv.values)
    return [kv]


def test_standing_reply_cache_resumes_cut_where_a_retokenized_reply_diverges():
    """A reply whose text re-tokenizes differently (code) still shares its keys up to the divergence: the
    follow-up resumes the standing rows cut there instead of restoring an older checkpoint (Qwen2.5-3B 8K code
    turn 2: 0.138 s from the 8192 checkpoint vs 0.098 s)."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)
    ids = list(range(1300))
    rows = _plain(1206)
    coordinator.offer_standing(ids[:1206], rows, extra_hash=7)
    follow = (
        ids[:1100] + [9000, 9001] + ids[1102:]
    )  # the reply tokens differ from 1100 on
    hit = lookup(coordinator, follow)
    assert hit["prefix_len"] == 1100 and hit["warm_cache"] is rows and hit["standing"]
    assert all(c.offset == 1100 for c in rows)
    assert coordinator.take_standing() is None
    # a hybrid cache (recurrent state) cannot be cut: it is not resumed
    hybrid = _cache(1206)
    coordinator.offer_standing(ids[:1206], hybrid, extra_hash=7)
    miss = lookup(coordinator, follow)
    assert miss is None or miss["warm_cache"] is not hybrid

    # any cut is lossless, so a divergence early in the held tokens resumes too (down to the exact-cache minimum)
    rows = _plain(1206)
    coordinator.offer_standing(ids[:1206], rows, extra_hash=7)
    other = ids[:500] + [9999] * 800
    hit = lookup(coordinator, other)
    assert hit["prefix_len"] == 500 and hit["warm_cache"] is rows

    # a shared head shorter than the minimum is not reused
    rows = _plain(1206)
    coordinator.offer_standing(ids[:1206], rows, extra_hash=7)
    short = ids[: manager.exact_cache_min_tokens - 1] + [9999] * 800
    miss = lookup(coordinator, short)
    assert miss is None or miss["warm_cache"] is not rows


def test_standing_reply_cache_is_found_by_another_generators_coordinator():
    """Every generator binds its own coordinator: the reply's group offered the standing cache
    on its coordinator and the follow-up's lookup ran on a new one, so it never resumed (8K
    turn 2 cached 8192 of 8358, t2-standdiag 2026-11-02). The slot lives on the manager."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    first, second = _coordinator(manager), _coordinator(manager)
    assert first is not second
    ids = list(range(1300))
    rows = _cache(1206)
    first.offer_standing(ids[:1206], rows, extra_hash=7)
    hit = lookup(second, ids)
    assert hit["prefix_len"] == 1206 and hit["warm_cache"] is rows
    assert first.take_standing() is None and second.take_standing() is None


def test_retry_of_the_last_turn_hits_the_checkpoint_it_restored_bit_identically():
    """A retry sends the previous turn's prompt again. Its reply's longer checkpoint supersedes
    the restored one; the restored one is kept, so the retry restores it, and the output is the
    arrays the first turn restored (2026-11-12: a retry fell back to 30720 and re-prefilled 2339
    tokens, 2.95 s)."""
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)
    ids = list(range(1300))
    manager.store_exact_cache(
        ids[:1024], _cache(1024), extra_hash=7
    )  # a checkpoint on the grid
    assert coordinator.store_decode_tail(
        ids[:1206], _cache(1206), extra_hash=7
    )  # off the grid
    turn = ids[:1250]
    first = lookup(coordinator, turn)
    assert first["prefix_len"] == 1206
    manager.begin_request()  # the next turn's reply is stored in a later request
    assert coordinator.store_decode_tail(ids[:1290], _cache(1290), extra_hash=7)
    retry = lookup(coordinator, turn)
    assert retry["prefix_len"] == 1206
    for a, b in zip(first["warm_cache"], retry["warm_cache"], strict=True):
        if hasattr(a, "keys"):
            assert a.offset == b.offset == 1206
            assert mx.array_equal(a.keys, b.keys) and mx.array_equal(a.values, b.values)


def test_a_follow_up_that_re_renders_the_reply_shares_the_turn_start_boundary():
    # Qwen3.5 (thinking off): turn 1 ends "assistant \n <think> \n\n </think> \n\n"; turn 2 renders that reply without the think block.
    think, close, nl = 777, 778, 5
    head = [900, 846] + list(range(10, 90)) + [901]
    user1 = [900, 846] + list(range(100, 140)) + [901]
    turn1 = head + user1 + [900, 74455, nl, think, nl, close, nl]
    reply = list(range(300, 320))
    turn2 = (
        head
        + user1
        + [900, 74455, nl]
        + reply
        + [901]
        + [900, 846, 200, 201, 901]
        + [900, 74455, nl, think, nl, close, nl]
    )
    mgr = _mgr(
        prefill_stride=64,
        prefill_alignment=64,
        prefill_boundary_tokens=(think, close),
        prefill_assistant_header=(900, 74455),
        prefill_message_end=901,
    )
    start = len(head) + len(user1) + 2  # just after the role token
    assert turn1[:start] == turn2[:start]
    assert (
        turn1[start + 1] != turn2[start + 1]
    )  # the renderings diverge right after the newline
    cuts1 = _coordinator(mgr).checkpoint_lengths(turn1, set())
    cuts2 = _coordinator(mgr).checkpoint_lengths(turn2, set())
    assert start in cuts1 and start in cuts2
    # turn 1 stores its state there (the next turn restores it); turn 2's earlier assistant start is only a cut
    c1 = _coordinator(mgr)
    c1.checkpoint_lengths(turn1, set())
    assert start in c1._store_lengths


def test_a_family_without_split_invariant_prefill_gets_no_turn_start_cut():
    # alignment 0 = no split-invariant prefill (Flash-Next, generic, text-mode 9B): a turn-start cut would split its
    # cold prefill there and change its bits, so none is added until the family declares the invariance
    think, close, nl = 777, 778, 5
    head = (
        [900, 846] + list(range(10, 91)) + [901]
    )  # the turn start is not on the 64 grid
    user1 = [900, 846] + list(range(100, 140)) + [901]
    turn1 = head + user1 + [900, 74455, nl, think, nl, close, nl]
    kw = dict(
        prefill_stride=64,
        prefill_boundary_tokens=(think, close),
        prefill_assistant_header=(900, 74455),
        prefill_message_end=901,
    )
    start = len(head) + len(user1) + 2
    plain = _mgr(**kw)
    assert plain.last_turn_start(turn1) == 0
    assert start not in plain.semantic_boundaries(turn1)
    assert start not in plain._semantic_boundaries_loop(turn1)
    assert start not in _coordinator(plain).checkpoint_lengths(turn1, set())
    aligned = _mgr(prefill_alignment=64, **kw)
    assert aligned.last_turn_start(turn1) == start // 64 * 64


def test_a_stored_reply_length_is_not_a_cut_point_of_an_unrelated_prompt():
    """A reply cache's length used to be remembered bare: the next lookup of any prompt sliced its own longer entry at that
    length (a partial hit off the cold prefill's chunk grid; tiny-qwen3dense apc_hit_equals_cold, 11-24). The tail is
    matched by the digest of its tokens, so only a prompt that starts with the reply is resumed there."""
    from mlx_vlm.models.cache import KVCache

    def plain(n):  # a plain attention cache: it can be sliced at any block boundary
        kv = KVCache()
        kv.update_and_fetch(mx.ones((1, 1, n, 4)), mx.ones((1, 1, n, 4)))
        mx.eval(kv.keys, kv.values)
        return [kv]

    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)
    reply = list(range(1200))
    assert coordinator.store_decode_tail(reply, plain(1200), extra_hash=7)
    other = [5000 + i for i in range(1700)]
    manager.store_exact_cache(other[:1600], plain(1600), extra_hash=7)
    hit = lookup(coordinator, other)
    assert hit is None or hit["prefix_len"] != 1200
    follow_up = reply + [
        9000 + i for i in range(40)
    ]  # the real follow-up still resumes it
    assert lookup(coordinator, follow_up)["prefix_len"] == 1200


def test_clearing_the_ram_tier_forgets_the_reply_caches_it_dropped():
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)
    ids = list(range(1300))
    assert coordinator.store_decode_tail(ids[:1206], _cache(1206), extra_hash=7)
    coordinator.offer_standing(ids[:1206], _cache(1206), extra_hash=7)
    manager.clear_tier("ram")
    assert not manager.__dict__.get("_decode_tail_lengths")
    assert manager.__dict__.get("_standing") is None
