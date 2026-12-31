"""A video that carries sound, as the pieces a model that hears its videos was trained on: one picture and the second of
sound that goes with it, in turn (MiniCPM-o's omni input)."""

from __future__ import annotations

import base64
import io
import math
import wave
from typing import Any

import numpy as np

RATE = 16000
MAX_UNITS = 64  # the release's own bound on the frames of one video; a longer one gets longer pieces
MAX_SOUND_S = 600  # a video's sound is held in memory and read in one prompt: ten minutes are some 6,000 positions


def _sound(path: str) -> np.ndarray | None:
    """The video's sound as mono PCM16 at 16 kHz, or None when it has none."""
    import av

    with av.open(path) as container:
        if not container.streams.audio:
            return None
        resampler = av.AudioResampler(format="s16", layout="mono", rate=RATE)
        pieces = []
        held = 0
        for frame in container.decode(container.streams.audio[0]):
            for f in resampler.resample(frame):
                pieces.append(f.to_ndarray().reshape(-1))
                held += pieces[-1].size
            if held > MAX_SOUND_S * RATE:
                raise ValueError(
                    f"a video with sound may be at most {MAX_SOUND_S // 60} minutes long"
                )
        pieces += [f.to_ndarray().reshape(-1) for f in resampler.resample(None)]
    return np.concatenate(pieces) if pieces else None


def _pictures(path: str, times: list[float]) -> list[bytes]:
    """A JPEG of the first frame at or after each of ``times``, the last frame for a time past the end."""
    import av

    out: list[bytes] = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        last = None
        for frame in container.decode(stream):
            last = frame
            at = frame.time
            if at is None:  # a frame without a timestamp answers for no moment
                continue
            while len(out) < len(times) and at >= times[len(out)] - 1e-6:
                out.append(_jpeg(frame))
            if len(out) == len(times):
                return out
        if last is None:
            raise ValueError(
                "could not read any frames from the video (check the file)"
            )
        out += [_jpeg(last)] * (len(times) - len(out))
    return out


def _jpeg(frame: Any) -> bytes:
    raw = io.BytesIO()
    frame.to_image().convert("RGB").save(raw, "JPEG", quality=90)
    return raw.getvalue()


def _wav(pcm: np.ndarray) -> bytes:
    raw = io.BytesIO()
    with wave.open(raw, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(RATE)
        out.writeframes(pcm.astype("<i2").tobytes())
    return raw.getvalue()


def parts(path: str, max_frames: int = 0) -> list[dict] | None:
    """Request content parts for the video at ``path``: a picture, then the sound up to the next one. None when the
    video has no sound, so that it goes the way every video goes. ``max_frames``: the server's bound on the pictures of
    one video, when it is below ``MAX_UNITS``."""
    import av

    pcm = _sound(path)
    if pcm is None or not pcm.size:
        return None
    with av.open(path) as container:
        stream = container.streams.video[0]
        if stream.duration and stream.time_base:
            seconds = float(stream.duration * stream.time_base)
        else:
            seconds = (container.duration or 0) / av.time_base
    units = min(MAX_UNITS, max_frames or MAX_UNITS, max(1, math.ceil(seconds - 0.05)))
    length = max(seconds, len(pcm) / RATE) / units
    out: list[dict] = []
    for k, picture in enumerate(_pictures(path, [k * length for k in range(units)])):
        url = "data:image/jpeg;base64," + base64.b64encode(picture).decode()
        out.append({"type": "image_url", "image_url": {"url": url}})
        stop = len(pcm) if k == units - 1 else round((k + 1) * length * RATE)
        piece = pcm[round(k * length * RATE) : stop]
        if piece.size:
            data = base64.b64encode(_wav(piece)).decode()
            out.append(
                {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
            )
    return out
