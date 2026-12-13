"""Is this clip silence? The one test the transcription route and engine use to skip a model call.

The old gate asked for one 30 ms frame above an RMS of 0.01 (about -40 dBFS): quiet but real speech (a far-field or low-gain
recording) never reached the model and came back as an empty transcript. This test is conservative the other way: a clip is
silence only when its loudest sample over the WHOLE clip is below ``SILENCE_DBFS`` (-60 dBFS, a peak of 0.001), so only a
digitally silent file or noise far under any speech is skipped. The bound was chosen from the 28 sample clips of the Cohere
Transcribe 2 repositories (quietest peak -42 dBFS), pure silence and dither-level noise (see tests/unit/test_audio_silence.py).
"""

from __future__ import annotations

import io

SILENCE_DBFS = -60.0
_PEAK = 10.0 ** (SILENCE_DBFS / 20.0)


def is_silent_samples(samples) -> bool:
    """True when every sample of the (float, -1..1) clip is under the silence bound; an empty clip is silent."""
    import numpy as np

    x = np.asarray(samples)
    if x.size == 0:
        return True
    return bool(float(np.max(np.abs(x))) < _PEAK)


def is_silent_bytes(data: bytes) -> bool:
    """Decode an upload (WAV of any bit depth, MP3, FLAC, ...) and test it. A file that cannot be decoded is not
    called silent: the model's own loader gets to say what is wrong with it."""
    try:
        from mlx_audio import audio_io

        from .audio_wav import wav_with_true_sizes

        samples, _sr = audio_io.read(
            io.BytesIO(wav_with_true_sizes(data)), dtype="float32", nchannels=1
        )
    except Exception:
        return False
    return is_silent_samples(samples)
