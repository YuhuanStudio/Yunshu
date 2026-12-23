"""In-process transcoding (PyAV): the encoded bytes decode back to the source samples (flac exactly, lossy codecs
within a stated SNR), carry the right container, and a video's audio track comes out as 16 kHz mono PCM16."""

from __future__ import annotations

import asyncio
import io
import math
import wave

import numpy as np
import pytest

av = pytest.importorskip("av")

from fastapi import HTTPException  # noqa: E402

from yunshu_engine import audio_codec  # noqa: E402
from yunshu_gateway.routers import audio  # noqa: E402


def _tone(rate: int, channels: int, seconds: float = 1.0):
    t = np.arange(int(rate * seconds)) / rate
    x = (
        (0.4 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1230 * t)) * 32767
    ).astype("<i2")
    if channels == 2:
        x = np.stack([x, x // 2], 1).reshape(-1)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(x.tobytes())
    return buf.getvalue(), x


def _decode(data: bytes, rate: int, channels: int) -> np.ndarray:
    c = av.open(io.BytesIO(data))
    layout = "mono" if channels == 1 else "stereo"
    r = av.AudioResampler(format="s16", layout=layout, rate=rate)
    out = []
    for f in c.decode(audio=0):
        out += [g.to_ndarray().reshape(-1) for g in r.resample(f)]
    out += [g.to_ndarray().reshape(-1) for g in r.resample(None)]
    return np.concatenate(out).astype(float)


def _snr(x: np.ndarray, y: np.ndarray) -> float:
    """Best SNR over the encoder delay (up to 2400 samples)."""
    x = x.astype(float)
    best = None
    for lag in range(0, 2400):
        n = min(len(x), len(y) - lag)
        if n <= 0:
            break
        err = float(np.mean((x[:n] - y[lag : lag + n]) ** 2))
        best = err if best is None else min(best, err)
    return 10 * math.log10(float(np.mean(x**2)) / best)


@pytest.mark.parametrize("rate,channels", [(24000, 1), (44100, 2)])
def test_flac_is_lossless(rate, channels):
    wav, x = _tone(rate, channels)
    y = _decode(audio_codec.encode_wav(wav, "flac"), rate, channels)
    assert y.shape == x.shape and (y == x).all()


@pytest.mark.parametrize("fmt,floor", [("mp3", 20.0), ("opus", 30.0), ("aac", 20.0)])
@pytest.mark.parametrize("rate,channels", [(24000, 1), (44100, 2)])
def test_lossy_codecs_decode_back_within_snr(fmt, floor, rate, channels):
    wav, x = _tone(rate, channels)
    y = _decode(audio_codec.encode_wav(wav, fmt), rate, channels)
    assert _snr(x, y) > floor


def test_containers():
    wav, _ = _tone(24000, 1, 0.5)
    assert audio_codec.encode_wav(wav, "opus")[:4] == b"OggS"
    assert audio_codec.encode_wav(wav, "flac")[:4] == b"fLaC"
    aac = audio_codec.encode_wav(wav, "aac")
    assert aac[0] == 0xFF and aac[1] & 0xF0 == 0xF0  # ADTS sync
    mp3 = audio_codec.encode_wav(wav, "mp3")
    assert mp3[:3] == b"ID3" or mp3[0] == 0xFF


def test_transcode_route_helper_labels_what_it_returns():
    wav, _ = _tone(24000, 1, 0.3)
    for fmt in ("mp3", "opus", "aac", "flac"):
        body, mime = audio._transcode_wav(wav, fmt)
        assert mime == audio._AUDIO_MIME[fmt] and body != wav
    with pytest.raises(audio._EncodeError, match="mp3"):
        audio._transcode_wav(b"not a wav", "mp3")


def test_a_missing_encoder_is_named(monkeypatch):
    def missing(*a):
        raise ImportError("No module named 'av'")

    monkeypatch.setattr(audio_codec, "encode_wav", missing)
    with pytest.raises(audio._EncodeError, match="yunshu\\[audio\\]"):
        audio._transcode_wav(_tone(8000, 1, 0.1)[0], "mp3")


def test_speech_answers_mp3_when_no_format_is_asked_for():
    assert audio.TTSRequest(model="m", input="x").response_format == "mp3"


def _mp4_with_audio(path: str, rate: int = 44100, seconds: float = 1.0) -> np.ndarray:
    wav, x = _tone(rate, 2, seconds)
    with av.open(path, "w", format="mp4") as out:
        stream = out.add_stream("aac", rate=rate, layout="stereo")
        r = av.AudioResampler(
            format="fltp", layout="stereo", rate=rate, frame_size=1024
        )
        f = av.AudioFrame.from_ndarray(x.reshape(1, -1), format="s16", layout="stereo")
        f.sample_rate = rate
        for g in [*r.resample(f), *r.resample(None)]:
            for p in stream.encode(g):
                out.mux(p)
        for p in stream.encode(None):
            out.mux(p)
    return x


def test_audio_track_comes_out_as_16k_mono_pcm16(tmp_path):
    src = str(tmp_path / "v.mp4")
    _mp4_with_audio(src)
    dst = str(tmp_path / "a.wav")
    audio_codec.extract_audio_wav(src, dst)
    with wave.open(dst, "rb") as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        assert (
            abs(w.getnframes() - 16000) < 2000
        )  # one second, minus / plus codec padding
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    assert np.abs(pcm).max() > 3000  # the tone, not silence


def test_video_only_file_is_415_no_audio(tmp_path):
    cv2 = pytest.importorskip("cv2")
    src = str(tmp_path / "silent.mp4")
    w = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 4.0, (32, 32))
    for _ in range(4):
        w.write(np.zeros((32, 32, 3), dtype=np.uint8))
    w.release()
    with pytest.raises(HTTPException) as e:
        asyncio.run(audio._extract_audio_from_video(src))
    assert e.value.status_code == 415 and "no audio stream" in e.value.detail


def test_undecodable_file_is_415(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video at all")
    with pytest.raises(HTTPException) as e:
        asyncio.run(audio._extract_audio_from_video(str(bad)))
    assert e.value.status_code == 415
