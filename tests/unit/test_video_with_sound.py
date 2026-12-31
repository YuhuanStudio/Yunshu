"""A video that carries sound reaches a model that hears it as pictures and seconds of sound in turn."""

import base64
import io
import wave
from fractions import Fraction

import numpy as np
import pytest

from yunshu_engine import video_sound

av = pytest.importorskip("av")


def clip(path, seconds, sound=True):
    with av.open(str(path), "w") as out:
        video = out.add_stream("mpeg4", rate=2)
        video.width = video.height = 64
        video.pix_fmt = "yuv420p"
        audio = out.add_stream("aac", rate=44100) if sound else None
        if audio:
            audio.layout = "stereo"
        for i in range(int(seconds * 2)):
            picture = np.full((64, 64, 3), 40 * i % 255, np.uint8)
            for packet in video.encode(av.VideoFrame.from_ndarray(picture, "rgb24")):
                out.mux(packet)
        for packet in video.encode():
            out.mux(packet)
        if audio:
            tone = np.sin(np.arange(int(seconds * 44100)) / 20).astype(np.float32)
            for at in range(0, len(tone), 1024):
                chunk = np.stack([tone[at : at + 1024]] * 2).astype(np.float32)
                frame = av.AudioFrame.from_ndarray(chunk, "fltp", "stereo")
                frame.sample_rate, frame.pts = 44100, at
                frame.time_base = Fraction(1, 44100)
                for packet in audio.encode(frame):
                    out.mux(packet)
            for packet in audio.encode():
                out.mux(packet)


def samples(part):
    raw = io.BytesIO(base64.b64decode(part["input_audio"]["data"]))
    with wave.open(raw, "rb") as wav:
        assert (wav.getframerate(), wav.getnchannels()) == (16000, 1)
        return wav.getnframes()


def test_each_second_gets_its_picture_and_its_sound(tmp_path):
    clip(tmp_path / "talk.mp4", 3)
    parts = video_sound.parts(str(tmp_path / "talk.mp4"))
    assert [p["type"] for p in parts] == ["image_url", "input_audio"] * 3
    heard = [samples(p) for p in parts[1::2]]
    assert heard[:2] == [16000, 16000]
    assert sum(heard) == pytest.approx(48000, abs=4000)  # the codec pads its ends


def test_a_video_without_sound_goes_the_usual_way(tmp_path):
    clip(tmp_path / "quiet.mp4", 2, sound=False)
    assert video_sound.parts(str(tmp_path / "quiet.mp4")) is None


def test_a_long_video_keeps_all_its_sound_in_longer_pieces(tmp_path, monkeypatch):
    monkeypatch.setattr(video_sound, "MAX_UNITS", 2)
    clip(tmp_path / "long.mp4", 4)
    parts = video_sound.parts(str(tmp_path / "long.mp4"))
    assert [p["type"] for p in parts] == ["image_url", "input_audio"] * 2
    assert sum(samples(p) for p in parts[1::2]) >= 60000


@pytest.mark.asyncio
async def test_only_a_model_that_hears_videos_gets_the_pieces(tmp_path):
    from yunshu_engine.engine_media import MediaMixin

    clip(tmp_path / "talk.mp4", 2)

    class Engine(MediaMixin):
        def __init__(self, kind):
            self._config = {"model_type": kind}

        async def _video_file_paths(self, messages):
            return [str(tmp_path / "talk.mp4")]

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video_url", "video_url": {"url": "file://talk.mp4"}},
                {"type": "text", "text": "what was said?"},
            ],
        }
    ]
    heard = await Engine("minicpmo5_5")._with_video_sound(messages)
    kinds = [p["type"] for p in heard[0]["content"]]
    assert kinds == ["image_url", "input_audio", "image_url", "input_audio", "text"]
    assert await Engine("qwen3_5")._with_video_sound(messages) is messages


def test_a_video_has_bounds_on_its_sound_and_the_server_on_its_pictures(
    tmp_path, monkeypatch
):
    clip(tmp_path / "talk.mp4", 4)
    parts = video_sound.parts(str(tmp_path / "talk.mp4"), max_frames=2)
    assert [p["type"] for p in parts] == ["image_url", "input_audio"] * 2
    monkeypatch.setattr(video_sound, "MAX_SOUND_S", 2)
    with pytest.raises(ValueError, match="at most"):
        video_sound.parts(str(tmp_path / "talk.mp4"))
