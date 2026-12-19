"""In-process audio transcoding with PyAV (the ``audio`` extra): WAV to mp3 / opus / aac / flac for speech
responses, and the audio track of an uploaded video as 16 kHz mono PCM16 WAV for ASR. No subprocess, no system
ffmpeg."""

from __future__ import annotations

import io
import wave
from typing import cast

# response_format -> (container format, codec)
_TARGETS: dict[str, tuple[str, str]] = {
    "mp3": ("mp3", "libmp3lame"),
    "opus": ("ogg", "libopus"),
    "aac": ("adts", "aac"),
    "flac": ("flac", "flac"),
}

# codecs with a fixed set of accepted sample rates: resample to the nearest accepted one
_OPUS_RATES = (48000, 24000, 16000, 12000, 8000)


class NoAudioStreamError(ValueError):
    """The container holds no audio stream (a video-only file)."""


def _read_wav(wav_bytes: bytes) -> tuple[bytes, int, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getsampwidth() != 2:
            raise ValueError(
                f"only 16-bit PCM WAV can be encoded, got {wf.getsampwidth() * 8}-bit"
            )
        return wf.readframes(wf.getnframes()), wf.getframerate(), wf.getnchannels()


def encode_wav(wav_bytes: bytes, fmt: str) -> bytes:
    """The WAV's samples encoded as ``fmt`` (mp3, opus in Ogg, aac in ADTS, flac)."""
    import av
    import numpy as np

    container_fmt, codec = _TARGETS[fmt]
    pcm, rate, channels = _read_wav(wav_bytes)
    if channels not in (1, 2):
        raise ValueError(f"{channels}-channel audio cannot be encoded as {fmt}")
    out_rate = min(_OPUS_RATES, key=lambda r: abs(r - rate)) if fmt == "opus" else rate
    layout = "mono" if channels == 1 else "stereo"
    samples = np.frombuffer(pcm, dtype="<i2").reshape(1, -1)
    buf = io.BytesIO()
    with av.open(buf, "w", format=container_fmt) as out:
        # every codec in _TARGETS is an audio codec, so add_stream returns an AudioStream
        stream = cast(
            "av.AudioStream", out.add_stream(codec, rate=out_rate, layout=layout)
        )
        sample_fmt = stream.codec_context.format
        # an opened audio encoder always has a sample format
        assert sample_fmt is not None
        resampler = av.AudioResampler(
            format=sample_fmt.name,
            layout=layout,
            rate=out_rate,
            frame_size=stream.codec_context.frame_size or None,
        )
        frame = av.AudioFrame.from_ndarray(samples, format="s16", layout=layout)
        frame.sample_rate = rate
        for f in [*resampler.resample(frame), *resampler.resample(None)]:
            for packet in stream.encode(f):
                out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    return buf.getvalue()


def extract_audio_wav(path: str, out_path: str, rate: int = 16000) -> None:
    """The first audio stream of ``path`` as mono 16-bit WAV at ``rate`` into ``out_path``.

    Raises ``NoAudioStreamError`` for a file without audio and ``ValueError`` for one that cannot be decoded."""
    import av

    try:
        container = av.open(path)
    except Exception as e:  # noqa: BLE001 - PyAV raises its own error family
        raise ValueError(f"cannot open the file: {e}") from e
    with container:
        if not container.streams.audio:
            raise NoAudioStreamError(path)
        stream = container.streams.audio[0]
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        chunks: list[bytes] = []
        try:
            for frame in container.decode(stream):
                for f in resampler.resample(frame):
                    chunks.append(bytes(f.planes[0])[: f.samples * 2])
            for f in resampler.resample(None):
                chunks.append(bytes(f.planes[0])[: f.samples * 2])
        except Exception as e:  # noqa: BLE001
            raise ValueError(f"cannot decode the audio track: {e}") from e
    with wave.open(out_path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"".join(chunks))
