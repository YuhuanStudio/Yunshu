"""realtime audio-out sample-rate, ANE non-mean refusal, chat string image_url,
data:audio subtype.

(HIGH): realtime audio output hardcoded 24 kHz, ignoring the TTS engine's real
  sample_rate → a non-24 kHz model (dia=44.1k) played at the wrong pitch/speed. Resample from
  the engine's real rate to the format target (24 kHz pcm16 / 8 kHz g711).
(HIGH): the ANE traced wrapper bakes MEAN pooling; a CLS/LAST model served via ANE was
  silently mean-pooled (wrong embedding space). Refuse ANE compilation for non-mean models so
  they use the correct MLX path.
a bare-string image_url part ({"image_url": "https://…"}) crashed messages_have_images with an
  AttributeError → opaque 500 (now coerced → clean handling).
a subtype-less data:audio URL raised IndexError → 500 (image fix not swept to
  audio).
"""

from __future__ import annotations

import math
import struct

from tests.support.gateway_registry import registry
from yunshu_gateway.realtime.session import RealtimeSession


def test_resample_converts_rate_streaming():
    s = RealtimeSession.__new__(RealtimeSession)
    s.registry = registry()
    s._pcm16_lin_state = None
    n = 44100
    pcm = struct.pack(
        f"<{n}h",
        *[int(8000 * math.sin(2 * math.pi * 440 * i / 44100)) for i in range(n)],
    )
    out = b""
    for c in (pcm[:30000], pcm[30000:60000], pcm[60000:]):
        out += s._resample_pcm16_linear(c, 44100, 24000, "_pcm16_lin_state")
    got = len(out) // 2
    assert 23900 < got < 24100, got  # 44100 input @44.1k → ~24000 @24k


def test_passthrough_when_rate_equal():
    s = RealtimeSession.__new__(RealtimeSession)
    s.registry = registry()
    pcm = b"\x01\x02\x03\x04"
    assert s._resample_pcm16_linear(pcm, 24000, 24000, "_x") == pcm
