"""A clip under one 100-frame block is convolved at its own length, as Fish's encoder does."""

import pytest

mx = pytest.importorskip("mlx.core")
pytest.importorskip("mlx_vlm")

from yunshu_engine.arch.fish_omni.vlm import encode_clips  # noqa: E402
from yunshu_engine.turn_detect.audio_encoder import AudioEncoder  # noqa: E402


def test_a_short_clip_is_not_padded_and_a_long_tail_still_is():
    mx.random.seed(5)
    model = AudioEncoder(width=32, heads=4, ffn=48, layers=2, channels=4, output_dim=16)
    mel = mx.random.normal((1, 128, 178))
    short = encode_clips(model, mel[:, :, :78], mx.ones((1, 78), mx.int32))
    assert short.shape == (10, 16)
    assert mx.allclose(short, model(mel[0, :, :78])[0]).item()
    padded = mx.pad(mel[0, :, :78], [(0, 0), (0, 22)])
    assert not mx.allclose(short, model(padded)[0, :10], atol=1e-6, rtol=0).item()
    long = encode_clips(model, mel, mx.ones((1, 178), mx.int32))
    whole = model(mx.pad(mel[0], [(0, 0), (0, 22)]))[0, :23]
    assert mx.allclose(long, whole).item()
    with pytest.raises(ValueError, match="whole 100-frame blocks"):
        model(mel[0])
