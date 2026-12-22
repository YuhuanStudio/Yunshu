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


def test_a_probe_that_cannot_run_refuses():
    def broken(_images):
        raise RuntimeError("no processor")

    failed, seconds = probe(broken, ["a", "b", "c"], {9})
    assert failed == "probe error: RuntimeError" and seconds >= 0
    # no placeholder in the prompt: nothing was shown to be independent
    failed, _ = probe(lambda _: ([1, 2, 3], _features(3)), ["a", "b", "c"], {9})
    assert failed.startswith("probe error")


def test_the_probe_compares_up_to_the_second_medium():
    ids = [1, 9, 9, 2, 9, 9]
    heads = {"b": mx.ones((1, 6, 4)), "c": None}
    heads["c"] = mx.concatenate([mx.ones((1, 4, 4)), mx.zeros((1, 2, 4))], axis=1)

    def run(images):
        return ids, {"inputs_embeds": heads[images[1]]}

    assert probe(run, ["a", "b", "c"], {9})[0] == passed
    heads["c"] = mx.zeros((1, 6, 4))
    assert probe(run, ["a", "b", "c"], {9})[0] == "embeddings"
