"""SPEC-90: an image added to a conversation leaves the cached prefix before it reachable."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from tests.support.apc_manager_support import _cache, _coordinator, _mgr
from yunshu_engine.apc_manager import _sequence_hash
from yunshu_engine.media_keys import (
    cut_outside_spans,
    describe,
    file_digest,
    image_key_ids,
    key_media_ids,
    layout_digest,
)

PAD = 100  # the image placeholder
START, END = 98, 99  # vision_start / vision_end, ordinary tokens


def _image(n: int) -> list[int]:
    return [START, *[PAD] * n, END]


def _keys(ids, images, grids=None):
    grids = grids or [(1, 4, 4)] * len(images)  # 16 patches, merge 2: 4 placeholders
    return image_key_ids(ids, {PAD}, images, grids, 2)


def _turns(*images: bytes) -> list[int]:
    ids = [1, 2, 3]
    for i, _ in enumerate(images):
        ids += [10 + i, *_image(4), 20 + i]
    return ids


def test_a_later_image_leaves_every_earlier_key_as_it_was():
    one, two, three = (bytes([i]) * 32 for i in (1, 2, 3))
    before = _keys(_turns(one, two), [one, two])
    after = _keys(_turns(one, two, three), [one, two, three])
    assert after[: len(before)] == before
    # and the text before the first image is the text-only turn's
    assert after[:4] == _turns(one)[:4]


def test_two_images_of_one_size_never_match():
    a, b = b"a" * 32, b"b" * 32
    ka, kb = _keys(_turns(a), [a]), _keys(_turns(b), [b])
    assert len(ka) == len(kb)
    assert all(x != y for x, y in zip(ka, kb, strict=True) if x < 0 or y < 0)
    n = len(ka)
    assert _sequence_hash(tuple(ka), 7, 16) != _sequence_hash(tuple(kb), 7, 16)
    assert ka[:5] == kb[:5] and ka[5] != kb[5] and n > 5


def test_an_image_edited_in_the_middle_keeps_the_prefix_up_to_it():
    a, b, c, d = (x * 32 for x in (b"a", b"b", b"c", b"d"))
    old = _keys(_turns(a, b, c), [a, b, c])
    new = _keys(_turns(a, d, c), [a, d, c])
    first = next(i for i, (x, y) in enumerate(zip(old, new, strict=True)) if x != y)
    assert first == _turns(a, b, c).index(11) + 2  # first placeholder of image 2


def test_the_grid_is_part_of_the_content():
    a = b"a" * 32
    wide = _keys(_turns(a), [a], [(1, 2, 8)])
    square = _keys(_turns(a), [a], [(1, 4, 4)])
    assert wide != square


def test_runs_that_do_not_line_up_with_the_images_keep_the_whole_salt():
    a = b"a" * 32
    assert _keys(_turns(a), [a, a]) is None  # more images than runs
    assert _keys(_turns(a), [a], [(1, 8, 8)]) is None  # wrong run length


def test_content_ids_are_media_and_cannot_be_tokens():
    a = b"a" * 32
    keys = _keys(_turns(a), [a])
    media = key_media_ids(keys, {PAD})
    assert media == {t for t in keys if t < 0} and len(media) == 4
    assert all(-(2**31) <= t < 0 for t in media)


def test_a_checkpoint_never_ends_inside_an_image():
    a = b"a" * 32
    ids = [1] * 6 + _image(4) + [2] * 6
    keys = image_key_ids(ids, {PAD}, [a], [(1, 4, 4)], 2)
    start, end = 7, 11

    def every(n):
        return n

    for n in range(1, len(ids)):
        cut = cut_outside_spans(keys, n, every)
        assert cut == (n if not start < n < end else start), n
    # a moved cut lands on the grid in front of the image; a cut outside one stays where it is
    for n in range(1, len(ids)):
        cut = cut_outside_spans(keys, n, lambda m: m // 4 * 4)
        assert cut == (n if not start < n < end else 4), n


def _turn_keys(*images: bytes) -> list[int]:
    ids = [900, 901, *range(20)]
    for i, _ in enumerate(images):
        ids += [30 + i, *_image(40), *range(2000 + 200 * i, 2060 + 200 * i)]
    digests = list(images)
    return image_key_ids(ids, {PAD}, digests, [(1, 8, 20)] * len(digests), 2)


def test_the_next_turn_restores_the_checkpoint_before_its_new_image():
    one, two, other = (x * 32 for x in (b"1", b"2", b"3"))
    manager = _mgr()
    first = _turn_keys(one)
    manager.store_exact_cache(first[:-1], _cache(len(first) - 1))
    _, hit = manager.lookup_exact_cache(_turn_keys(one, two))
    assert hit == len(first) - 1
    # the same token ids with another first image reach nothing past it
    _, hit = manager.lookup_exact_cache(_turn_keys(other, two))
    assert hit == 0


def test_a_job_keys_its_prompt_by_content_when_the_media_prompt_brings_keys():
    from yunshu_engine.batch_runner import _keys

    job = SimpleNamespace(ids=[1, 2], prompt_kwargs=None)
    assert _keys(job) == [1, 2]
    job.prompt_kwargs = {"yunshu_key_ids": [1, -5]}
    assert _keys(job) == [1, -5]


def _runner(scope=""):
    from yunshu_engine.batch_runner import BatchRunner

    runner = BatchRunner.__new__(BatchRunner)
    runner.model = SimpleNamespace(
        config=SimpleNamespace(vision_config=SimpleNamespace(spatial_merge_size=2))
    )
    runner._media_probe = scope
    runner._proc_fp = "processor-1"
    runner._media_token_ids = frozenset({PAD})
    return runner


class _Ids:
    def __init__(self, ids):
        self.ids = ids

    def __getitem__(self, _):
        return SimpleNamespace(tolist=lambda: self.ids)


class _Grid:
    def __init__(self, rows):
        self.rows = rows

    def tolist(self):
        return self.rows

    def __array__(self, dtype=None, copy=None):
        return np.array(self.rows, dtype=dtype)


def test_the_runner_keys_images_by_file_content_only_where_declared(tmp_path):
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    a.write_bytes(b"A" * 100)
    b.write_bytes(b"B" * 100)
    ids = _Ids(_turns(b"x"))
    raw = {"image_grid_thw": _Grid([(1, 4, 4)])}

    def key(path, runner=None, before=None, **media):
        runner = runner or _runner()
        before = [file_digest(str(path))] if before is None else before or None
        return runner._media_key_ids(ids, [str(path)], raw, before, **media)[0]

    keys_a, keys_b = key(a), key(b)
    assert keys_a != keys_b and len(keys_a) == len(ids.ids)
    a2 = tmp_path / "copy.png"
    a2.write_bytes(b"A" * 100)  # the same picture from another temp file
    assert key(a2) == keys_a
    # a model the probe refuses keys every medium at every position, by the same function
    together = key(a, _runner(scope="positions"))
    assert together != keys_a and together[0] < 0 and len(together) == len(keys_a)
    # another processor setting is another key; a file rewritten under the processor gets none
    other = _runner()
    other._proc_fp = "processor-2"
    assert key(a, other) != keys_a
    # a file that changed while it was read (no digests): the processed arrays name the content, so the same
    # content is found again and another one never
    raw["pixel_values"] = [[1.0, 2.0]]
    changed = key(a, before=False)
    assert changed[0] < 0 and changed == key(a, before=False)
    raw["pixel_values"] = [[1.0, 3.0]]
    assert key(a, before=False) != changed
    nameless = _runner()
    nameless._proc_fp = None  # a processor without settings to read
    assert key(a, nameless)[0] < 0 and key(a, nameless) == key(a, nameless)
    del raw["pixel_values"]
    # audio or video beside the image: not probed, so every medium counts at every position
    sound = key(a, audio=[[0.0, 1.0]])
    assert sound[0] < 0 and sound != key(a, audio=[[0.0, 2.0]])


def test_the_driver_reads_content_keys_for_cache_cuts_and_media_marks():
    from yunshu_engine.round_driver.driver import Request, RoundDriver, _keys

    keys = image_key_ids(
        [1] * 6 + _image(8) + [2] * 6, {PAD}, [b"a" * 32], [(1, 4, 8)], 2
    )
    req = Request(ids=[1] * 6 + _image(8) + [2] * 6, max_tokens=1, sampling=None)
    assert _keys(req) is req.ids
    req.key_ids, req.span_keys = keys, True
    assert _keys(req) is keys

    driver = RoundDriver.__new__(RoundDriver)
    driver._media_ids = {PAD}
    row = SimpleNamespace(req=req)
    assert driver._row_media(row) == {t for t in keys if t < 0}

    asked = {}

    def lengths(ids, media, cut, **kw):
        asked.update(ids=ids, media=media)
        return [cut(n) for n in (4, 10, 20)]

    coordinator = SimpleNamespace(
        manager=SimpleNamespace(aligned_points=False), checkpoint_lengths=lengths
    )
    # 10 is inside the image (placeholders 7..15): the cut moves in front of it
    assert driver._checkpoints(coordinator, row, set()) == [4, 7, 20]
    assert asked == {"ids": keys, "media": frozenset()}


def test_a_turn_ending_in_a_screenshot_stores_a_checkpoint_in_front_of_it():
    """The planned cuts fall inside the newest image; the moved one must be one the store accepts (real coordinator)."""
    ids = [900, 901, *range(2000, 3000), START, *[PAD] * 620, END, *range(3000, 3020)]
    keys = image_key_ids(ids, {PAD}, [b"a" * 32], [(1, 40, 62)], 2)
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)

    def cut(n):
        return cut_outside_spans(keys, n, manager.align_prefill_boundary)

    lengths = coordinator.checkpoint_lengths(keys, frozenset(), cut=cut)
    image_start = ids.index(START) + 1
    best = max(n for n in lengths if n < len(keys))
    assert best == manager.align_prefill_boundary(image_start)
    for n in coordinator._store_lengths:
        assert not coordinator.store_declines(n), n
        assert cut(n) == n
    assert best in coordinator._store_lengths
    assert manager.store_exact_cache(keys[:best], _cache(best), extra_hash=7)
    # the next turn replaces nothing before its own new image
    following = [*keys, *range(4000, 4050)]
    hit = coordinator.lookup(
        following,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: False,
    )
    assert hit is not None and hit["prefix_len"] == best


def _engine_plan(monkeypatch, *, keyed: bool):
    """``Engine._resolve_prompt_cache_plan`` of an agent turn: text, an image, more text, and a tool result that ends in
    a screenshot, with fewer than 64 tokens behind it. Endpoints are given in the rendered template's positions."""
    from yunshu_engine.engine import Engine

    plain = [900, 901, *range(2000, 2900), START, PAD, END]
    plain += [*range(3000, 3100), START, PAD, END, 3200, 3201]
    ids = []
    for t in plain:
        ids += [PAD] * 620 if t == PAD else [t]
    first, second = (i for i, t in enumerate(plain) if t == PAD)
    keys = image_key_ids(ids, {PAD}, [b"a" * 32, b"b" * 32], [(1, 40, 62)] * 2, 2)
    # before the earlier image; in front of the newest one; right behind it (floors into its placeholders)
    marks = [(600, 300), (second, 300), (second + 1, 3600)]
    monkeypatch.setattr(
        "yunshu_engine.prompt_caching.rendered_boundaries",
        lambda *a, **k: {
            "points": list(marks),
            "writes": list(marks),
            "lookup_points": [n for n, _ in marks],
        },
    )
    engine = Engine.__new__(Engine)
    engine._tokenizer = SimpleNamespace(encode=lambda *a, **k: list(plain))
    engine._processor = None
    engine._model = SimpleNamespace(config=SimpleNamespace(image_token_id=PAD))
    engine._apc_backend = _mgr(prefill_stride=2048, prefill_alignment=64)
    engine._apply_vlm_template_with_cache = lambda *a, **k: "prompt"
    plan = {"markers": {"M": 300}, "tools": {}, "messages": [], "protocol": "anthropic"}
    pkw = {"yunshu_key_ids": keys, "yunshu_span_keys": True} if keyed else {}
    resolved = engine._resolve_prompt_cache_plan(plan, [], ids, pkw, False, None)
    image_one = (ids.index(PAD), ids.index(PAD) + 620)
    image_two = (ids.index(PAD, image_one[1]), ids.index(PAD, image_one[1]) + 620)
    return resolved, engine._apc_backend, ids, keys, (image_one, image_two)


def test_the_engine_keeps_and_moves_cache_control_endpoints_of_a_keyed_prompt(
    monkeypatch,
):
    plan, manager, ids, keys, images = _engine_plan(monkeypatch, keyed=True)
    writes = dict(plan["writes"])
    # 1: an endpoint in front of an earlier image stays
    assert 576 in writes and 576 in plan["lookup_points"]
    assert 576 in dict(plan["points"])
    # 2: none ends inside an image or off the grid
    for n in [*writes, *dict(plan["points"]), *plan["lookup_points"]]:
        assert n % 64 == 0 and not any(a < n < b for a, b in images), n
    # 3: the prompt-end checkpoint is one that is written
    assert plan["tail"] in writes
    # 4: endpoints that meet keep the longest ttl
    front = manager.align_prefill_boundary(images[1][0])
    assert writes[front] == 3600 and sorted(writes) == sorted(set(writes))
    # 5: once it is stored, the next turn may restore from it
    coordinator = _coordinator(manager)
    coordinator._publish_checkpoint_policy(tuple(keys[: plan["tail"]]), 7, plan, ())
    key = _sequence_hash(tuple(keys[: plan["tail"]]), 7, manager.block_size)
    assert key in manager._tail_keys


def test_the_engine_keeps_the_old_rule_without_content_keys(monkeypatch):
    plan, _, _, _, images = _engine_plan(monkeypatch, keyed=False)
    # 6: a restored prefix must leave a text-only suffix
    for n in [*dict(plan["writes"]), *plan["lookup_points"]]:
        assert n >= images[1][1], n


def test_the_store_paths_plan_with_the_cut_the_row_planned_with():
    ids = [900, 901, *range(2000, 2900), START, *[PAD] * 620, END, *range(3000, 3020)]
    keys = image_key_ids(ids, {PAD}, [b"a" * 32], [(1, 40, 62)], 2)
    manager = _mgr(prefill_stride=2048, prefill_alignment=64)
    coordinator = _coordinator(manager)

    def cut(n):
        return cut_outside_spans(keys, n, manager.align_prefill_boundary)

    planned = coordinator.checkpoint_lengths(keys, frozenset(), cut=cut)
    stored = coordinator._store_lengths
    # what store_checkpoint and the deferred stores call: no cut passed
    assert coordinator.checkpoint_lengths(keys, set(), begin=False) == planned
    assert coordinator._store_lengths == stored
    for n in stored:
        assert not coordinator.store_declines(n), n
    # the next row's plan does not inherit it
    text = list(range(5000, 6000))
    coordinator.checkpoint_lengths(text, set())
    assert coordinator._cut is None


def test_two_images_of_one_size_get_two_drafter_window_keys(monkeypatch):
    from yunshu_engine.blocks import window_store
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    ids = [1] * 6 + _image(4) + [2] * 6
    stored: dict = {}
    seeded = []
    monkeypatch.setattr(
        window_store, "put", lambda key, layers, size: stored.__setitem__(key, layers)
    )
    monkeypatch.setattr(window_store, "get", stored.get)
    driver = RoundDriver.__new__(RoundDriver)
    driver.window_salt = lambda salt: (salt, "target")
    driver.dflash = SimpleNamespace(
        can_draft=True,
        window=lambda row: [row.layer],
        seed=lambda _row, layers: seeded.append(layers[0].digest),
    )

    def row(digest):
        keys = image_key_ids(ids, {PAD}, [digest * 32], [(1, 4, 4)], 2)
        req = Request(ids=ids, max_tokens=1, sampling=None, key_ids=keys)
        layer = SimpleNamespace(nbytes=1, shape=(1, 8), digest=digest)
        return SimpleNamespace(
            req=req, salt=7, hit=len(ids), layer=layer, window_keys=set()
        )

    first, second = row(b"a"), row(b"b")
    driver._store_window(first, len(ids))
    driver._store_window(second, len(ids))
    assert len(stored) == 2
    assert len(first.window_keys) == len(second.window_keys) == 1
    assert first.window_keys.isdisjoint(second.window_keys)
    driver._seed_window(first)
    driver._seed_window(second)
    assert seeded == [b"a", b"b"]


def test_the_scope_of_a_refused_model_matches_only_the_same_media_set():
    one, two, three = (bytes([i]) * 32 for i in (1, 2, 3))

    def keys(ids, *images, by_span=False):
        return image_key_ids(ids, {PAD}, list(images), None, 1, b"p", by_span)

    first = keys(_turns(one, two), one, two)
    assert keys(_turns(one, two), one, two) == first
    other = keys(_turns(one, three), one, three)
    assert first[0] != other[0]  # a later image changes the key at position 0
    assert first[:4] != _turns(one)[:4]  # and no text-only prefix is shared with it
    assert keys(_turns(one, two), one, two, by_span=True)[:4] == _turns(one)[:4]


def test_a_refused_models_prompt_keeps_the_text_only_suffix_rule():
    from yunshu_engine.media_keys import span_scope
    from yunshu_engine.round_driver.driver import Request, RoundDriver

    keys = image_key_ids([1, 2, PAD, 3], {PAD}, [b"a" * 32], None, 1, by_span=False)
    assert not span_scope({"yunshu_key_ids": keys, "yunshu_span_keys": False})
    req = Request(ids=[1, 2, PAD, 3], max_tokens=1, sampling=None, key_ids=keys)
    driver = RoundDriver.__new__(RoundDriver)
    driver._media_ids = {PAD}
    asked = {}
    coordinator = SimpleNamespace(
        checkpoint_lengths=lambda ids, media, **kw: asked.update(kw=kw) or [3]
    )
    assert driver._checkpoints(coordinator, SimpleNamespace(req=req), set()) == [3]
    assert "cut" not in asked["kw"]  # the coordinator's own media rule decides


def test_videos_of_another_shape_or_time_step_get_other_keys():
    runner = _runner()
    ids = _Ids([1, 2, PAD, PAD, 3])

    def keys(frames, seconds):
        raw = {
            "input_ids": None,
            "second_per_grid_ts": seconds,
            "video_grid_thw": [[1, 2, 2]],
        }
        return runner._media_key_ids(ids, [], raw, None, videos=[frames])[0]

    black = [[[0.0] * 4] * 2]
    wide = [[[0.0] * 2] * 4]  # the same bytes in another shape
    assert keys(black, [1.0]) == keys(black, [1.0])
    assert keys(black, [1.0]) != keys(wide, [1.0])
    assert keys(black, [1.0]) != keys(black, [2.0])


def _turn_keys_of(runner, ids, image_paths=(), digests=None, **media):
    """Keys of a prompt whose processor also returns a per-position output, as long as the prompt."""
    raw = {
        "input_ids": np.zeros((1, len(ids))),
        "mm_token_type_ids": np.zeros((1, len(ids))),
    }
    return runner._media_key_ids(_Ids(ids), list(image_paths), raw, digests, **media)[0]


def test_the_next_turn_of_a_prompt_keyed_as_a_whole_keeps_its_keys(tmp_path):
    """Token types as long as the prompt follow from the token ids; in the name they changed every key each turn."""
    first = [1, 2, PAD, PAD, 3]
    second = [*first, 4, 5, 6]
    video = [[[0.0] * 4] * 2]
    runner = _runner()
    one = _turn_keys_of(runner, first, videos=[video])
    assert _turn_keys_of(runner, second, videos=[video])[: len(one)] == one
    path = tmp_path / "a.png"
    path.write_bytes(b"A" * 10)
    refused = _runner(scope="embeddings")
    digests = [file_digest(str(path))]
    one = _turn_keys_of(refused, first, [str(path)], digests)
    assert one[0] < 0
    assert _turn_keys_of(refused, second, [str(path)], digests)[: len(one)] == one


def test_an_output_that_cannot_be_named_is_never_reused():
    raw = {"input_ids": np.zeros((1, 4)), "extra": np.array([object()], dtype=object)}
    assert layout_digest(raw) != layout_digest(raw)
    with pytest.raises(TypeError):
        describe(np.array([object()], dtype=object))


def test_layout_names_media_fields_even_when_their_length_matches_prompt():
    import numpy as np

    ids = np.zeros((1, 3), dtype=int)
    a = {"input_ids": ids, "media_layout": np.array([[1, 2, 3]])}
    b = {"input_ids": ids, "media_layout": np.array([[3, 2, 1]])}
    assert layout_digest(a) != layout_digest(b)


def test_layout_skips_prompt_fields_by_name_and_last_axis():
    import numpy as np

    a = {
        "input_ids": np.zeros((1, 3)),
        "position_ids": np.zeros((3, 1, 3)),
        "token_type_ids": np.zeros((1, 3)),
    }
    b = {
        "input_ids": np.zeros((1, 4)),
        "position_ids": np.ones((3, 1, 4)),
        "token_type_ids": np.ones((1, 4)),
    }
    assert layout_digest(a) == layout_digest(b)


@pytest.mark.parametrize(
    "family,field,shape",
    [
        ("mllama", "cross_attention_mask", lambda n: (1, n, 2, 4)),
        ("deepseekocr", "images_seq_mask", lambda n: (1, n)),
        ("deepseekocr_2", "images_seq_mask", lambda n: (1, n)),
        ("deepseek_vl_v2", "labels", lambda n: (1, n)),
    ],
)
def test_whole_prompt_layout_survives_next_turn(family, field, shape):
    first = {
        "input_ids": np.zeros((1, 10)),
        field: np.zeros(shape(10)),
        "aspect_ratio_ids": np.array([[1]]),
    }
    second = {
        "input_ids": np.zeros((1, 15)),
        field: np.ones(shape(15)),
        "aspect_ratio_ids": np.array([[1]]),
    }
    assert layout_digest(first) == layout_digest(second)
    first_ids = [1, 2, PAD, PAD, 5, 6, 7, 8, 9, 10]
    second_ids = first_ids + [11, 12, 13, 14, 15]

    def keys(ids, raw):
        return image_key_ids(
            ids,
            {PAD},
            [b"same image", layout_digest(raw)],
            None,
            1,
            b"processor",
            by_span=False,
        )

    assert keys(first_ids, first) == keys(second_ids, second)[:10]
    second["aspect_ratio_ids"] = np.array([[2]])
    assert layout_digest(first) != layout_digest(second)


@pytest.mark.parametrize("by_span", [True, False])
def test_the_same_media_in_another_order_of_kinds_get_other_keys(by_span):
    """H99 B1: a picture and a video of one length. The digests are listed pictures first however the prompt orders
    them, so only the placeholder ids say which run is which."""
    from yunshu_engine import media_keys

    picture, video = 151655, 151656
    digests = [b"p" * 32, b"v" * 32]
    keys = [
        media_keys.image_key_ids(
            [1, *[a] * 4, 2, *[b] * 4, 3],
            {picture, video},
            digests,
            None,
            1,
            by_span=by_span,
        )
        for a, b in ((picture, video), (video, picture))
    ]
    assert keys[0] != keys[1]
    assert keys[0][1:5] != keys[1][1:5]
