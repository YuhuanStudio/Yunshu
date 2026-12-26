"""C27: a media prompt on a grid layer ends its cold plan one token short too, so a resend restores all but its last token.

gemma-4 image prompts (za-mediarestore) restored 0 of 362 / 647 / 1692 tokens and 2048 of 4067: the tail cut skipped every prompt that holds a media
token, and the grid floor of a short prompt is 0, so such a prompt had no checkpoint at all.
"""

import pytest

mx = pytest.importorskip("mlx.core")

from tests.support.apc_manager_support import _cache, _coordinator, _mgr  # noqa: E402
from yunshu_engine.blocks.span import AtomGrid  # noqa: E402

GRID = AtomGrid(2048, 1 << 60, 4096)
IMG = 262144  # an image placeholder token id


@pytest.fixture(autouse=True)
def cpu_arrays():
    device = mx.default_device()
    mx.set_default_device(mx.cpu)
    yield
    mx.set_default_device(device)


def prompt(text_before=100, image=256, text_after=290):
    return (
        list(range(1, text_before + 1))
        + [IMG] * image
        + list(range(5000, 5000 + text_after))
    )


def lookup(coordinator, ids, media_prefix=True):
    return coordinator.lookup(
        ids,
        extra_hash=7,
        safe_lookup_min=0,
        suffix_is_text_only=lambda _: True,
        prefix_has_media=lambda _: media_prefix,
    )


def test_a_short_media_prompt_gets_a_checkpoint_one_token_before_its_end():
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    ids = prompt()
    assert _coordinator(manager).checkpoint_lengths(ids, {IMG}) == [len(ids) - 1]


def test_a_resent_media_prompt_restores_all_but_its_last_token():
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    c = _coordinator(manager)
    ids = prompt()
    c.checkpoint_lengths(ids, {IMG})
    assert manager.store_exact_cache(ids[:-1], _cache(len(ids) - 1), extra_hash=7)
    hit = lookup(_coordinator(manager), ids)
    assert hit is not None and hit["prefix_len"] == len(ids) - 1


def test_a_media_span_at_the_very_end_is_not_cut():
    manager = _mgr(prefill_stride=2048, prefill_grid=GRID)
    ids = (
        list(range(1, 400)) + [IMG] * 256
    )  # the prompt ends inside the image: the last token is media
    assert _coordinator(manager).checkpoint_lengths(ids, {IMG}) == []


def test_a_point_moves_behind_the_media_as_upstream_moves_it():
    import random

    from mlx_vlm.apc import adjust_prefix_to_text_suffix_boundary

    from yunshu_engine.apc_manager import _behind_media, _media_end

    rng = random.Random(3)
    for _ in range(300):
        ids = [IMG if rng.random() < 0.2 else 5 for _ in range(rng.randrange(1, 40))]
        media = {IMG} if rng.random() < 0.8 else set()
        n, limit = rng.randrange(-1, 45), rng.randrange(-1, 45)
        assert _behind_media(n, _media_end(ids, media), limit) == (
            adjust_prefix_to_text_suffix_boundary(
                ids, n, media, max_prefix_tokens=limit
            )
        ), (ids, n, limit)


def test_many_turn_points_read_the_prompt_a_fixed_number_of_times(monkeypatch):
    """Each of a conversation's points read the whole prompt again: 2.4 s on the MLX thread (production, 12-26)."""
    from mlx_vlm import apc as upstream

    ids = prompt(text_after=4000)
    scans = []
    real = upstream.media_token_spans

    def counted(tokens, media):
        scans.append(len(tokens))
        return real(tokens, media)

    monkeypatch.setattr(upstream, "media_token_spans", counted)
    seen = {}
    for points in (3, 300):
        c = _coordinator(_mgr())
        plan = {"points": [(400 + 10 * i, 300) for i in range(points)]}
        monkeypatch.setattr(c, "request", lambda ids, plan=plan: plan, raising=False)
        scans.clear()
        lengths = c.checkpoint_lengths(ids, {IMG}, extra_hash=7)
        seen[points] = len(scans)
        assert lengths and min(lengths) >= 356  # none in front of or inside the image
    assert seen[3] == seen[300] <= 4, seen
