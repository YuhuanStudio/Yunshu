"""An audio clip is encoded once: its rows of the prompt embeddings are kept by content beside the images'."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from yunshu_engine.feature_cache import FeatureStore

mx = pytest.importorskip("mlx.core")

from yunshu_engine import audio_features, media_probe  # noqa: E402

PAD = 9


class Features:
    def __init__(self, embeds):
        self.inputs_embeds = embeds

    def to_dict(self):
        return {"inputs_embeds": self.inputs_embeds}


class Model:
    """Each clip's rows are its value plus the slot index; a padded frame never reaches them."""

    def __init__(self):
        self.encoded = []

    def get_input_embeddings(
        self, input_ids, pixel_values=None, mask=None, input_features=None, **data
    ):
        embeds = mx.repeat(input_ids[..., None].astype(mx.float32), 2, axis=-1)
        if input_features is not None:
            lengths = data["feature_attention_mask"].sum(axis=1).tolist()
            rows = []
            for i, n in enumerate(lengths):
                self.encoded.append(float(input_features[i, 0].item()))
                rows.append(
                    input_features[i, : int(n)][:, None] + mx.arange(int(n))[:, None]
                )
            flat = embeds.reshape(-1, 2)
            slots = [i for i, t in enumerate(input_ids[0].tolist()) if t == PAD]
            flat[mx.array(slots)] = mx.broadcast_to(
                mx.concatenate(rows), (len(slots), 2)
            )
            embeds = flat.reshape(embeds.shape)
        return Features(embeds)


def prompt(*clips):
    ids, width = [1], max(n for _, n in clips)
    for _, n in clips:
        ids += [2, *[PAD] * n, 3]
    features = mx.array([[v] * width for v, _ in clips], dtype=mx.float32)
    mask = mx.array([[1] * n + [0] * (width - n) for _, n in clips])
    data = {"input_features": features, "feature_attention_mask": mask}
    return mx.array([ids]), data


def run(model, store, *clips):
    ids, data = prompt(*clips)
    keys = [("audio", "front", v) for v, _ in clips]
    return audio_features.embed(model, ids, None, data, {PAD}, store, keys)


def test_only_a_new_clip_is_encoded_and_the_prompt_is_the_whole_one():
    model, store = Model(), FeatureStore(1 << 20)
    first = run(model, store, (100.0, 3))
    second = run(model, store, (100.0, 3), (200.0, 5))
    assert model.encoded == [100.0, 200.0]
    ids, data = prompt((100.0, 3), (200.0, 5))
    whole = Model().get_input_embeddings(ids, **data)
    assert mx.array_equal(second.inputs_embeds, whole.inputs_embeds).item()
    assert first.inputs_embeds.shape[1] == 6


def test_a_request_cannot_change_what_the_next_one_is_handed():
    model, store = Model(), FeatureStore(1 << 20)
    first = run(model, store, (100.0, 3))
    first.inputs_embeds[:] = 0
    held = store.get(("audio", "front", 100.0, 3), "audio")
    held[:] = 0
    again = run(model, store, (100.0, 3))
    assert again.inputs_embeds[0, 2, 0].item() == 100.0


def test_clips_share_the_images_budget_and_leave_it_oldest_first():
    model, store = Model(), FeatureStore(100)
    store.put(("image",), mx.zeros((8,), mx.float32))
    run(model, store, (100.0, 4), (200.0, 6))
    assert store.nbytes() <= 100 and store.get(("image",)) is None


def test_placeholders_that_do_not_line_up_are_not_used():
    ids, data = prompt((1.0, 2), (2.0, 2))
    keys = [("k",)]
    assert (
        audio_features.embed(Model(), ids, None, data, {PAD}, FeatureStore(9), keys)
        is None
    )
    assert media_probe.passed == ""
