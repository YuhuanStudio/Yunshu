"""Runner -> round driver wiring of media prompts: embeddings, mRoPE positions, decode offset."""

from types import SimpleNamespace

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.batch_runner import BatchRunner  # noqa: E402


def runner():
    return BatchRunner(object(), object(), apc_manager=None)


def test_text_prompt_has_no_media_fields():
    r = runner()
    assert r._media_request(SimpleNamespace(prompt_kwargs=None)) == {}


def test_media_prompt_maps_to_request_fields():
    embeds = mx.zeros((1, 6, 4))
    pos = mx.arange(18, dtype=mx.int32).reshape(3, 1, 6)
    job = SimpleNamespace(
        prompt_kwargs={
            "inputs_embeds": embeds,
            "position_ids": pos,
            "rope_deltas": mx.array([[-3.0]]),
            "image_grid_thw": mx.array([[1, 2, 2]]),
        }
    )
    got = runner()._media_request(job)
    assert got["embeds"].shape == (6, 4)
    assert got["position_ids"].shape == (3, 6)
    assert bool(mx.array_equal(got["position_ids"], pos[:, 0, :]))
    assert got["rope_delta"] == -3


def test_unsupported_prompt_features_are_refused_not_dropped():
    job = SimpleNamespace(
        prompt_kwargs={
            "inputs_embeds": mx.zeros((1, 2, 4)),
            "deepstack_visual_embeds": [mx.zeros((1, 2, 4))],
        }
    )
    with pytest.raises(ValueError, match="deepstack_visual_embeds"):
        runner()._media_request(job)


def test_deepstack_rows_move_with_the_prompt_span():
    """A span behind the first image must get the second image's DeepStack rows, not the first's (H37 A)."""
    from yunshu_engine.round_driver.generic import PromptFeatures

    ids = [1, 9, 9, 2, 9, 9, 9, 3]
    mask = mx.array([[t == 9 for t in ids]])
    deep = mx.arange(2 * 5).reshape(2, 5)[
        ..., None
    ]  # 2 layers, one row per visual token
    feats = PromptFeatures(
        {
            "inputs_embeds": mx.zeros((1, 8, 2)),
            "visual_pos_masks": mask,
            "deepstack_visual_embeds": deep,
        },
        8,
    )
    span = feats.span(3, 8)  # behind the first image: the second image's three tokens
    assert span["visual_pos_masks"].tolist() == [[False, True, True, True, False]]
    assert span["deepstack_visual_embeds"][..., 0].tolist() == [[2, 3, 4], [7, 8, 9]]
    assert feats.span(0, 3)["deepstack_visual_embeds"][..., 0].tolist() == [
        [0, 1],
        [5, 6],
    ]
