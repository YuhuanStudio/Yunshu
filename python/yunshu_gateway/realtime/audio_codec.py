"""PCM / WAV helpers for the realtime socket."""

from __future__ import annotations

import functools
import logging

logger = logging.getLogger(__name__)


def _f32_to_pcm16_bytes(wav_f32) -> bytes:
    """float32 [-1,1] mono ndarray → int16 little-endian PCM bytes (24 kHz)."""
    import numpy as np

    arr = np.asarray(wav_f32, dtype=np.float32).reshape(-1)
    return (np.clip(arr, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _write_pcm16_wav(pcm: bytes, rate: int) -> str:
    """Write mono int16 PCM bytes to a temp WAV file; return its path."""
    import tempfile
    import wave

    fd, path = tempfile.mkstemp(suffix=".wav")
    import os as _os

    _os.close(fd)
    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm)
    return path


def _strip_wav_header(data: bytes) -> bytes:
    """Return raw PCM, stripping a leading RIFF/WAVE header if present.

    synthesize_stream() prepends a 44-byte WAV header to its FIRST chunk and
    synthesize() returns a full WAV file, but the OpenAI Realtime protocol requires
    response.audio.delta payloads to be RAW PCM16. Forwarding the header made the
    client decode it as garbage samples AND — since 44 isn't a multiple of 2 — misalign
    every 16-bit sample boundary for the whole turn (white-noise playback).
    """
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        off = 12
        while off + 8 <= len(data):
            cid = data[off : off + 4]
            sz = int.from_bytes(data[off + 4 : off + 8], "little")
            if cid == b"data":
                return data[off + 8 :]
            off += 8 + sz + (sz & 1)
        return data[44:]  # fallback: standard 44-byte PCM header
    return data


@functools.cache
def ulaw_table() -> list[int]:
    """G.711 mu-law decoding table (8-bit code -> 16-bit linear PCM), built once."""
    return build_ulaw_table()


@functools.cache
def alaw_table() -> list[int]:
    """G.711 A-law decoding table (8-bit code -> 16-bit linear PCM), built once."""
    return build_alaw_table()


def build_ulaw_table() -> list[int]:
    """Build μ-law to linear PCM decoding table (ITU-T G.711)."""
    table = [0] * 256
    for i in range(256):
        # Invert all bits (μ-law is transmitted complemented)
        val = ~i & 0xFF
        sign = (val & 0x80) >> 7
        exponent = (val >> 4) & 0x07
        mantissa = val & 0x0F
        linear = (mantissa << 3 | 0x84) << exponent
        linear -= 0x84
        # negate when the sign bit is SET (not clear). The old `if sign == 0`
        # inverted EVERY nonzero sample's polarity vs ITU-T G.711 — self-consistent
        # (encode+decode share the table, so loopback + the "37dB" self-test pass),
        # but garbled for any real telephony/SIP μ-law client (interop SNR ~-6 dB,
        # full-scale inversion). Verified 256/256 against ITU-T (audioop) after this flip.
        if sign:
            linear = -linear
        table[i] = max(-32768, min(32767, linear))
    return table


def build_alaw_table() -> list[int]:
    """Build A-law to linear PCM decoding table (ITU-T G.711)."""
    table = [0] * 256
    for i in range(256):
        val = i ^ 0x55  # A-law is XOR'd with 0x55
        sign = (val & 0x80) >> 7
        exponent = (val >> 4) & 0x07
        mantissa = val & 0x0F
        if exponent == 0:
            linear = (mantissa << 4) + 8
        else:
            # include the +8 half-step bias (0x108, not 0x100) so the decoded
            # value lands at the quantization-interval MIDPOINT per ITU-T G.711. The old
            # 0x100 left A-law ~6 dB below spec (error 8<<(exp-1), up to 512 at exp 7).
            # Verified 256/256 against ITU-T (audioop) after this fix.
            linear = (mantissa << 4 | 0x108) << (exponent - 1)
        if sign == 0:
            linear = -linear
        table[i] = max(-32768, min(32767, linear))
    return table


def decode_g711_ulaw(data: bytes) -> bytes:
    """Decode G.711 mu-law audio to 16-bit PCM."""
    import numpy as np

    table = np.asarray(ulaw_table(), dtype="<i2")
    return table[np.frombuffer(data, dtype=np.uint8)].tobytes()


def decode_g711_alaw(data: bytes) -> bytes:
    """Decode G.711 A-law audio to 16-bit PCM."""
    import numpy as np

    table = np.asarray(alaw_table(), dtype="<i2")
    return table[np.frombuffer(data, dtype=np.uint8)].tobytes()


# G.711 ENCODE: built by INVERTING the decode table (nearest decoded value), so encode -> decode
# round-trips optimally against our own decoder (verifiable without audio playback).
def build_encode_lut(decode_table: list[int]) -> bytes:
    import numpy as np

    codes = np.array(sorted(range(256), key=lambda c: decode_table[c]))
    vals = np.array([decode_table[c] for c in codes])
    pcm = np.arange(-32768, 32768)
    j = np.searchsorted(vals, pcm, side="left")  # bisect_left
    hi = np.minimum(j, 255)
    lo = np.maximum(j - 1, 0)
    # nearest decoded value; a tie goes to the lower one. Past either end: that end.
    pick_hi = np.abs(vals[hi] - pcm) < np.abs(vals[lo] - pcm)
    best = np.where(
        j <= 0,
        codes[0],
        np.where(j >= 256, codes[255], np.where(pick_hi, codes[hi], codes[lo])),
    )
    lut = np.empty(65536, dtype=np.uint8)
    lut[pcm & 0xFFFF] = best
    return lut.tobytes()


@functools.cache
def ulaw_encode_lut() -> bytes:
    return build_encode_lut(ulaw_table())


@functools.cache
def alaw_encode_lut() -> bytes:
    return build_encode_lut(alaw_table())


def resample_24k_to_8k(pcm16: bytes) -> tuple[bytes, bytes]:
    """24 kHz → 8 kHz PCM16: box-filter (average each group of 3) + decimate by 3.
    The averaging is a crude anti-alias so content >4 kHz doesn't fold back.

    Returns (resampled_pcm8k, leftover_pcm16) where leftover is the
    up-to-2 trailing samples that didn't fill a group of 3. The caller carries
    the leftover into the next chunk so resampling per streaming chunk no
    longer drops boundary samples or resets the decimation phase (which caused
    cumulative shortening + periodic clicks for g711 streaming clients)."""
    import numpy as np

    n = len(pcm16) // 2
    if n < 3:
        return b"", pcm16[: n * 2]
    groups = n // 3
    consumed = groups * 3
    s = np.frombuffer(pcm16, dtype="<i2", count=consumed).astype(np.int32)
    out = s.reshape(groups, 3).sum(axis=1) // 3  # floor division, like int //
    leftover = pcm16[consumed * 2 : n * 2]
    return out.astype("<i2").tobytes(), leftover
