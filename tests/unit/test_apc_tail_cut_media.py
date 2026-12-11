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
