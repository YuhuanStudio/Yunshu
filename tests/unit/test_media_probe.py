"""Whether each medium may be keyed at its own position is measured per model (``media_probe``), and fails closed."""

from __future__ import annotations

import pytest

mx = pytest.importorskip("mlx.core")

from yunshu_engine.media_probe import compare_head, passed, probe  # noqa: E402


def _features(tokens=8, **over):
    out = {
        "inputs_embeds": mx.ones((1, tokens, 4)),
        "position_ids": mx.broadcast_to(mx.arange(tokens)[None, None], (3, 1, tokens)),
        "per_layer_inputs": mx.ones((1, tokens, 2)),
    }
    out.update(over)
    return out


def test_equal_head_inputs_pass_whatever_the_tail_holds():
    a = _features()
    tail = mx.concatenate([mx.ones((1, 5, 4)), mx.zeros((1, 3, 4))], axis=1)
    assert compare_head(a, _features(inputs_embeds=tail), 5, 8) == passed


@pytest.mark.parametrize(
    "change,failed",
    [
        ({"inputs_embeds": mx.zeros((1, 8, 4))}, "embeddings"),
        ({"position_ids": mx.zeros((3, 1, 8), dtype=mx.int32)}, "positions"),
        ({"per_layer_inputs": mx.zeros((1, 8, 2))}, "per_layer_inputs"),
    ],
)
def test_a_head_input_that_follows_the_later_medium_is_named(change, failed):
    assert compare_head(_features(), _features(**change), 5, 8) == failed


def test_a_mask_that_attends_forward_and_cross_attention_are_refused():
    causal = mx.where(mx.tri(8, dtype=mx.bool_)[None, None], 0.0, -1e9)
    assert (
        compare_head(
            _features(attention_mask_4d=causal),
            _features(attention_mask_4d=causal),
            5,
            8,
        )
        == passed
    )
    forward = mx.zeros((1, 1, 8, 8))  # every position attends to every other
    assert (
        compare_head(
            _features(attention_mask_4d=forward),
            _features(attention_mask_4d=forward),
            5,
            8,
        )
        == "the head attends to later tokens"
    )
    states = _features(cross_attention_states=mx.ones((1, 4, 4)))
    assert "cross-attention" in compare_head(states, states, 5, 8)


def _pictures(_folder):
    return ["a", "b", "c"]


def test_a_probe_that_cannot_run_refuses():
    def broken(_images):
        raise RuntimeError("no processor")

    failed, seconds = probe(broken, _pictures, {9})
    assert failed == "probe error: RuntimeError" and seconds >= 0

    def unwritable(_folder):
        raise OSError("disk full")

    assert probe(broken, unwritable, {9})[0] == "probe error: OSError"
    # no placeholder in the prompt: nothing was shown to be independent
    failed, _ = probe(lambda _: ([1, 2, 3], _features(3)), _pictures, {9})
    assert failed.startswith("probe error")


def test_an_input_the_probe_does_not_know_refuses():
    assert (
        compare_head(
            _features(state=mx.ones((2, 2))), _features(state=mx.ones((2, 2))), 5, 8
        )
        == "unknown input state"
    )
    rows = [mx.ones((3, 4))]
    assert "unknown input" in compare_head(
        _features(extra=rows), _features(extra=rows), 5, 8
    )
    deep = _features(deepstack_visual_embeds=mx.ones((2, 3, 4)))
    assert "DeepStack" in compare_head(deep, deep, 5, 8)


def _prompt(images, depends_on_count=False):
    ids = [1, 9, 9] + ([2, 9, 9] if len(images) > 1 else [])
    value = float(len(images)) if depends_on_count else 1.0
    embeds = mx.full((1, len(ids), 4), value)
    if len(images) > 1:
        embeds[:, 4:] = float(ord(images[1])) if not depends_on_count else value
    return ids, {"inputs_embeds": embeds}


def test_the_probe_compares_up_to_the_second_medium_and_one_image_more():
    assert probe(_prompt, _pictures, {9})[0] == passed
    # an image treated by how many there are (tiling, padding to the largest) passes the first comparison only
    assert (
        probe(lambda im: _prompt(im, depends_on_count=True), _pictures, {9})[0]
        == "embeddings"
    )


def test_the_probe_pictures_have_content(tmp_path):
    from PIL import Image

    from yunshu_engine.media_probe import pictures

    paths = pictures(str(tmp_path))
    sizes = [Image.open(p).size for p in paths]
    assert len(set(sizes)) == 3
    assert all(len(Image.open(p).getcolors(1 << 20)) > 100 for p in paths)


def test_the_tolerance_is_a_few_units_of_the_dtype_relative_to_the_values():
    for scale in (
        1e-4,
        1.0,
        100.0,
    ):  # small embeddings are not passed by an absolute tolerance
        base = mx.full((1, 8, 4), scale, dtype=mx.bfloat16)
        a = _features(inputs_embeds=base)
        near = _features(
            inputs_embeds=(base.astype(mx.float32) * 1.01).astype(mx.bfloat16)
        )
        far = _features(
            inputs_embeds=(base.astype(mx.float32) * 1.2).astype(mx.bfloat16)
        )
        assert compare_head(a, near, 5, 8) == passed
        assert compare_head(a, far, 5, 8) == "embeddings"
        single = _features(inputs_embeds=mx.full((1, 8, 4), scale))
        assert (
            compare_head(
                single, _features(inputs_embeds=mx.full((1, 8, 4), scale * 1.01)), 5, 8
            )
            == "embeddings"
        )
