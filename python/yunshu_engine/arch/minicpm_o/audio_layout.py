"""How long a clip is at every stage of MiniCPM-o 5.5's hearing: samples, mel frames, encoder steps, audio tokens."""

from __future__ import annotations

SAMPLE_RATE = 16000
HOP = 160
PIECE_FRAMES = (
    3000  # the encoder's 30 s window: a longer clip is encoded piece by piece
)
CHUNK_STEPS = 50  # one second: a step attends to its own second and all before it
POOL = 5
MIN_SAMPLES = 2 * POOL * HOP  # one audio token


def encoder_steps(frames: int) -> int:
    return (frames - 1) // 2 + 1 if frames else 0


def frame_token_count(frames: int) -> int:
    """Audio tokens of ``frames`` mel frames, counted piece by piece."""
    whole, rest = divmod(frames, PIECE_FRAMES)
    return whole * (encoder_steps(PIECE_FRAMES) // POOL) + encoder_steps(rest) // POOL


def frame_count(samples: int) -> int:
    return -(-max(samples, MIN_SAMPLES) // HOP)


def audio_token_count(samples: int) -> int:
    return frame_token_count(frame_count(samples))
