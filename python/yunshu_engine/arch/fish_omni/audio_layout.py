"""Audio token geometry from the Fish Thinker frontend and encoder config."""


def audio_token_count(samples: int) -> int:
    """Number of projected audio slots after frontend padding and the CNN stem.

    Input is mono 16 kHz PCM. The frontend pads to a multiple of 640 samples;
    the non-centred 400-point STFT uses a 160-sample hop. The CNN resets on
    each 100-mel-frame block and applies three stride-2 convolutions.
    """
    if samples < 0:
        raise ValueError("sample count must be non-negative")
    if samples == 0:
        return 0
    padded = ((samples + 639) // 640) * 640
    frames = max(0, (padded - 400) // 160 + 1)
    full, tail = divmod(frames, 100)
    return full * 13 + (tail + 7) // 8
