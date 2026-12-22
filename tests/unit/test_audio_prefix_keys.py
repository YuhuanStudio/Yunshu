"""An earlier clip of a conversation keeps its key when a later turn adds one (audio-input chat)."""

from types import SimpleNamespace

import numpy as np

from yunshu_engine import media_probe
from yunshu_engine.batch_runner import BatchRunner

PAD = 99


class Ids:
    def __init__(self, ids):
        self.ids = ids

    def __getitem__(self, _):
        return SimpleNamespace(tolist=lambda: self.ids)


def runner(scope=""):
    r = BatchRunner.__new__(BatchRunner)
    r.model = SimpleNamespace(config=SimpleNamespace())
    r._audio_probe = scope
    r._proc_fp = "frontend-1"
    r._media_token_ids = frozenset({PAD})
    return r


def turns(n):
    ids = [1, 2]
    for i in range(n):
        ids += [3, PAD, PAD, 4, 10 + i]
    return ids


def keys(clips, scope=""):
    return runner(scope)._media_key_ids(
        Ids(turns(len(clips))), [], {}, None, clips, None
    )


def test_an_earlier_clip_keeps_its_key_when_another_joins():
    one, two, other = (np.full(8, v, np.float32) for v in (0.1, 0.2, 0.3))
    first, span = keys([one])
    assert span
    second, _ = keys([one, two])
    assert second[: len(first)] == first
    assert keys([other, two])[0][3] != second[3]


def test_a_model_the_probe_refuses_keys_every_clip_everywhere():
    one, two = (np.full(8, v, np.float32) for v in (0.1, 0.2))
    first, span = keys([one], scope="embeddings")
    assert not span
    assert keys([one, two], scope="embeddings")[0][: len(first)] != first


def test_encoder_inputs_are_not_prompt_state_but_embeddings_are():
    class X:
        def __init__(self, shape):
            self.shape = shape

    head = {"input_features": X((1, 128, 100))}
    other = {"input_features": X((2, 128, 350))}
    assert media_probe.compare_head(head, other, 4, 10) == media_probe.passed
    clips = media_probe.sounds("")
    assert [c.size for c in clips] == [16000, 32000, 56000]
