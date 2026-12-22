"""Audio token geometry from the Fish Thinker frontend and encoder config."""

SAMPLE_RATE = 16000
PAD_MULTIPLE = 640
BLOCK_FRAMES = 100  # one convolution block of the encoder: 13 tokens


def padded_samples(samples: int) -> int:
    """``samples`` rounded up to the frontend's ``pad_multiple``."""
    if samples < 0:
        raise ValueError("sample count must be non-negative")
    return (samples + PAD_MULTIPLE - 1) // PAD_MULTIPLE * PAD_MULTIPLE


def frame_token_count(frames: int) -> int:
    """Audio slots of ``frames`` mel frames: the CNN restarts on each 100-frame block and strides by 8."""
    full, tail = divmod(frames, BLOCK_FRAMES)
    return full * 13 + (tail + 7) // 8


def audio_token_count(samples: int) -> int:
    """Number of projected audio slots of a mono 16 kHz clip (non-centred 400-point STFT, hop 160)."""
    if samples == 0:
        return 0
    return frame_token_count(max(0, (padded_samples(samples) - 400) // 160 + 1))
