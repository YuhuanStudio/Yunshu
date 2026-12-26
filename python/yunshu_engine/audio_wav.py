"""WAV encode / inspect helpers shared by the TTS and ASR engines and the audio routes."""

from __future__ import annotations

import base64 as _base64
import contextlib
import io
import logging
import os as _os
import struct
import tempfile as _tempfile

import numpy as np

logger = logging.getLogger(__name__)

# Standard WAV header for 16-bit mono PCM
DEFAULT_SAMPLE_RATE = 24000


# how the containers a client sends begin: WAV, FLAC, Ogg, MP3 (tag or frame), AAC/ADTS, MP4/M4A, WebM, AIFF
_AUDIO_MAGIC = (
    b"RIFF",
    b"fLaC",
    b"OggS",
    b"ID3",
    b"\xff\xfb",
    b"\xff\xf3",
    b"\xff\xf2",
    b"\xff\xf1",
    b"\xff\xf9",
    b"\x00\x00\x00",
    b"\x1aE\xdf\xa3",
    b"FORM",
)


def _local_file(ref: str) -> str | None:
    """The file a path names, or None. A relative path comes from a request and names a file of the media directory,
    never one below the directory the server was started in; the route refuses an absolute one."""
    from . import settings
    from .paths import confine_local_media, media_dir

    if _os.path.isabs(ref) or settings.get_bool("YUNSHU_ALLOW_LOCAL_FILES"):
        return ref if _os.path.isfile(ref) else None
    inside = _os.path.join(media_dir(), ref)
    if not _os.path.isfile(inside):
        return None
    try:
        return confine_local_media(inside)  # a link may lead out of it
    except ValueError:
        return None


def materialize_ref_audio(ref_audio: str | None) -> tuple[str | None, str | None]:
    """Resolve a ref_audio argument to a local filesystem path.

    ``ref_audio`` may be either a path to an existing audio file or a raw
    base64-encoded audio blob (with or without ``data:audio/...;base64,``
    prefix). For base64 input we decode and write to a temporary WAV file so
    that ``mlx_audio.utils.load_audio`` (which only accepts paths) can read it.

    Returns:
        (path, tmpfile_to_delete) — caller is responsible for unlinking
        ``tmpfile_to_delete`` when it is not None.
    """
    if not ref_audio:
        return None, None
    payload = ref_audio
    is_url = payload.startswith("data:") and "," in payload
    if is_url:
        payload = payload.split(",", 1)[1]
    elif len(ref_audio) < 4096 and (local := _local_file(ref_audio)):
        return local, None
    # "/" is a base64 digit: it does not make a string a path. What decodes is the audio; the rest is a path that does not exist.
    try:
        audio_bytes = _base64.b64decode("".join(payload.split()), validate=True)
    except ValueError:
        audio_bytes = b""
    if not is_url and not audio_bytes.startswith(_AUDIO_MAGIC):
        audio_bytes = b""
    if not audio_bytes:
        shown = (
            ref_audio
            if len(ref_audio) <= 200
            else f"{ref_audio[:40]}... ({len(ref_audio)} characters)"
        )
        raise ValueError(
            f"reference audio is neither an existing file nor base64 audio: {shown}"
        )
    fd, tmp_path = _tempfile.mkstemp(prefix="yunshu_refaudio_", suffix=".wav")
    try:
        with _os.fdopen(fd, "wb") as fp:
            fp.write(audio_bytes)
    except Exception:
        with contextlib.suppress(OSError):
            _os.unlink(tmp_path)
        raise
    return tmp_path, tmp_path


def audio_to_wav_bytes(
    audio: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE
) -> bytes:
    """Convert float audio array to WAV bytes (16-bit mono PCM)."""
    audio = np.array(audio).flatten()
    # Guard NaN/Inf before clip — np.clip passes NaN through and NaN.astype(
    # int16) becomes 0 with a RuntimeWarning (silent click + log noise). Inf → ±1.0.
    audio = np.nan_to_num(audio, nan=0.0, posinf=1.0, neginf=-1.0)
    audio = np.clip(audio, -1.0, 1.0)
    pcm = (audio * 32767).astype(np.int16)
    return pcm_to_wav(pcm, sample_rate)


def wav_chunk_size(data_size: int) -> int:
    """Calculate RIFF chunk size with overflow protection.

    Standard WAV uses 32-bit unsigned ints, so max RIFF chunk size is
    0xFFFFFFFF (4,294,967,295 bytes).  The RIFF size field equals
    ``36 + data_size``.  If the audio exceeds ~4 GB this overflows and
    produces a corrupt header.

    For data that would overflow, raise ``ValueError`` — callers should
    split into multiple files or switch to a streaming format.
    """
    riff_size = 36 + data_size
    if riff_size > 0xFFFFFFFF:
        raise ValueError(
            f"WAV data_size={data_size} exceeds 4 GB limit "
            f"(RIFF chunk would overflow 32-bit field).  "
            f"Split the audio or use a streaming-capable container format."
        )
    return riff_size


def pcm_to_wav(
    pcm: np.ndarray, sample_rate: int = DEFAULT_SAMPLE_RATE, num_channels: int = 1
) -> bytes:
    """Encode 16-bit PCM samples into a WAV byte string."""
    buf = io.BytesIO()
    sample_width = 2
    num_frames = len(pcm)
    data_size = num_frames * num_channels * sample_width

    # RIFF header
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", wav_chunk_size(data_size)))
    buf.write(b"WAVE")
    # fmt chunk
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))  # chunk size
    buf.write(struct.pack("<H", 1))  # PCM format
    buf.write(struct.pack("<H", num_channels))
    buf.write(struct.pack("<I", sample_rate))
    buf.write(struct.pack("<I", sample_rate * num_channels * sample_width))
    buf.write(struct.pack("<H", num_channels * sample_width))
    buf.write(struct.pack("<H", sample_width * 8))
    # data chunk
    buf.write(b"data")
    buf.write(struct.pack("<I", data_size))
    buf.write(pcm.tobytes())

    return buf.getvalue()


def streaming_wav_header(sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes:
    """A header for audio whose length is not known yet: both sizes 0xFFFFFFFF, the streaming writers' mark. A reader
    takes all there is (0 reads as no audio, any other too-large number as a truncated file)."""
    unknown = b"\xff\xff\xff\xff"
    header = make_wav_header(0, sample_rate)
    return header[:4] + unknown + header[8:40] + unknown


def make_wav_header(
    data_size: int,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    num_channels: int = 1,
    streaming: bool = False,
) -> bytes:
    """Generate a WAV header for raw PCM data.

    Useful for streaming: prepend this header to raw PCM bytes so the client
    can play the audio as a standard WAV file.

    Args:
        data_size: Number of bytes of raw PCM data that will follow.
            Ignored when *streaming* is True.
        sample_rate: Sample rate in Hz.
        num_channels: Number of audio channels.
        streaming: If True, write ``data_size=0`` to signal an unknown-length
            stream.  Some WAV players (and the Yunshu gateway) interpret a
            zero-size data chunk as "read until EOF".  This avoids lying to
            the client about the total length.

    Returns:
        44-byte WAV header.
    """
    sample_width = 2  # 16-bit
    # 0 signals unknown length for streaming
    effective_data_size = 0 if streaming else data_size

    buf = io.BytesIO()
    buf.write(b"RIFF")
    buf.write(struct.pack("<I", wav_chunk_size(effective_data_size)))
    buf.write(b"WAVE")
    buf.write(b"fmt ")
    buf.write(struct.pack("<I", 16))
    buf.write(struct.pack("<H", 1))  # PCM
    buf.write(struct.pack("<H", num_channels))
    buf.write(struct.pack("<I", sample_rate))
    buf.write(struct.pack("<I", sample_rate * num_channels * sample_width))
    buf.write(struct.pack("<H", num_channels * sample_width))
    buf.write(struct.pack("<H", sample_width * 8))
    buf.write(b"data")
    buf.write(struct.pack("<I", effective_data_size))
    return buf.getvalue()


# ── WAV inspection ────────────────────────────────────────────────────────────


def wav_data_extent(
    declared: int, available: int, riff_size: int, file_size: int
) -> int:
    """Bytes of audio in a ``data`` chunk. A streamed WAV (``make_wav_header(streaming=True)``, ffmpeg pipes) declares
    0 or 0xFFFFFFFF: the audio is whatever follows. A declared size past the end of the file is a truncated file."""
    if declared == 0xFFFFFFFF or declared > available:
        return available
    if declared == 0 and available > 0 and file_size > riff_size + 8:
        return available  # RIFF size says "empty", the file says otherwise
    return declared


def wav_with_true_sizes(raw: bytes) -> bytes:
    """``raw`` with the RIFF / ``data`` size fields made true (a streamed or truncated WAV declares 0, 0xFFFFFFFF or
    more than the file holds), so a strict decoder reads the audio that is there. Not a WAV, or sizes already right:
    returned unchanged."""
    if raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        return raw
    riff_size = int.from_bytes(raw[4:8], "little")
    off = 12
    while off + 8 <= len(raw):
        cid = raw[off : off + 4]
        sz = int.from_bytes(raw[off + 4 : off + 8], "little")
        if cid == b"data":
            true = wav_data_extent(sz, len(raw) - (off + 8), riff_size, len(raw))
            if true == sz and riff_size + 8 == len(raw):
                return raw
            out = bytearray(raw[: off + 8 + true])
            out[4:8] = struct.pack("<I", len(out) - 8)
            out[off + 4 : off + 8] = struct.pack("<I", true)
            return bytes(out)
        off += 8 + sz + (sz & 1)
    return raw


def wav_audio_duration_s(audio_path: str) -> float | None:
    """Return the audio duration (seconds) by walking WAV chunks.

    Tolerates JUNK/LIST/other auxiliary chunks before fmt/data.  Returns
    None for non-WAV files or malformed headers (caller should fall back).
    """
    try:
        with open(audio_path, "rb") as f:
            head = f.read(4096)
    except Exception:
        return None
    if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
        return None
    sr = None
    channels = 1
    bits_per_sample = 16
    riff_size = int.from_bytes(head[4:8], "little")
    try:
        import os

        file_size = os.path.getsize(audio_path)
    except OSError:
        return None
    off = 12
    # We may need to read more than the first 4 KB if the data chunk is
    # earlier than that; but to get sr we usually only need the fmt chunk
    # which is small (16 bytes typical).
    while off + 8 <= len(head):
        chunk_id = head[off : off + 4]
        chunk_sz = int.from_bytes(head[off + 4 : off + 8], "little")
        if chunk_id == b"fmt " and chunk_sz >= 16 and off + 8 + 16 <= len(head):
            channels = int.from_bytes(head[off + 10 : off + 12], "little") or 1
            sr = int.from_bytes(head[off + 12 : off + 16], "little")
            bits_per_sample = int.from_bytes(head[off + 22 : off + 24], "little") or 16
        elif chunk_id == b"data":
            data_size = wav_data_extent(
                chunk_sz, file_size - (off + 8), riff_size, file_size
            )
            if sr and sr > 0:
                bytes_per_sample = max(1, bits_per_sample // 8)
                return data_size / (bytes_per_sample * channels) / sr
            return None
        off += 8 + chunk_sz + (chunk_sz & 1)
    # Data chunk past the prefix we read — peek further
    if sr is None:
        return None
    try:
        import os

        total = os.path.getsize(audio_path)
        # Approximate: subtract typical header overhead (~46-100 bytes); for
        # int16 mono this gives a close-enough estimate.
        approx_data = max(0, total - 100)
        return approx_data / (max(1, bits_per_sample // 8) * channels) / sr
    except Exception:
        return None


def decoded_audio_duration_s(audio_path: str) -> float | None:
    """Best-effort ACTUAL audio length (seconds) for compressed formats.

    The transcription `duration` field is defined (OpenAI) as the
    audio's length, but for non-WAV uploads (mp3/flac/ogg/m4a) the code fell back to the
    model's `total_time` — which is inference WALL-CLOCK, not audio duration — so a 3 s
    MP3 that took 1.2 s to decode reported duration 1.2. soundfile (libsndfile) covers
    flac/ogg/wav and mp3 where the lib supports it; m4a/aac may still fail → caller falls
    through to the segment-timestamp / last-resort path. Returns None on any failure.
    """
    try:
        import soundfile as sf

        info = sf.info(audio_path)
        if info.samplerate > 0:
            return info.frames / float(info.samplerate)
    except Exception:
        return None
    return None
