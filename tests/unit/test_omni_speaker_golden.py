"""Real tiny Qwen speech modules preserve pre-interface audio bytes and chunk boundaries."""

import hashlib
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import pytest

from tests.support.tiny_omni_speaker import checkpoint
from yunshu_engine.omni_talker import TalkerSpeaker, speech_tap_for

GOLDEN = Path(__file__).parents[1] / "fixtures" / "omni_speaker_golden.json"


def capture(model, media):
    ids = [1, 3, 10, 41 if media else 11, 2, 1, 4, 12]
    prompt = mx.array([ids])
    tap = speech_tap_for(model, ids)
    tap.absorb(
        mx.arange(len(ids) * 16).reshape(1, len(ids), 16).astype(mx.float32) / 100, 0
    )
    speaker = TalkerSpeaker(model, None, None)
    turn = speaker.turn(
        (prompt, ids, None, tap, None), "Ethan", limit=6, temperature=0, chunk_size=2
    )
    turn.finish([13, 14, 2])
    chunks = []
    while True:
        try:
            sound = turn.audio()
        except StopIteration:
            break
        if sound is not None:
            chunks.append(np.asarray(sound, dtype=np.float32).reshape(-1))
    turn.close()
    return {
        "chunk_samples": [len(x) for x in chunks],
        "audio_sha256": hashlib.sha256(
            b"".join(x.tobytes() for x in chunks)
        ).hexdigest(),
    }


@pytest.mark.parametrize("media", [False, True])
def test_tiny_checkpoint_audio_equals_before_the_speaker_interface(tmp_path, media):
    model = checkpoint(tmp_path)
    got = capture(model, media)
    expected = json.loads(GOLDEN.read_text())["media" if media else "text"]
    assert got == expected
    assert sum(got["chunk_samples"]) > 0
