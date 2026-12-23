"""A chat model that takes audio itself hears the committed turn: the conversation item keeps the audio, the prompt
carries it as an ``input_audio`` part (the same media path and prefix cache as ``/v1/chat/completions``), and the
ASR model, when the session asks for a transcript, writes it down after the reply.

The audio a session keeps is bounded; past the bound the oldest turns fall back to their transcript. It drops down
to half at once, so the prompt's beginning changes rarely.
"""

from __future__ import annotations

import base64
import io
import wave
from typing import Any

from .audio_codec import decode_g711_alaw, decode_g711_ulaw

GONE = "(earlier audio, no longer kept)"


def audio_mode(engine: Any) -> str | None:
    """``engine.audio_input`` of a chat engine: ``all``, ``last`` or None (text only: the ASR cascade)."""
    mode: str | None = getattr(engine, "audio_input", None)
    if mode not in ("all", "last") or not hasattr(engine, "generate_stream"):
        return None
    return mode


# what a client or the server may choose; ``auto`` is what a measurement supports for the model's declared inputs.
MODES = ("auto", "direct", "transcript")


def chosen(session_choice: object, server_choice: object) -> str:
    """``direct`` or ``transcript``: the session's choice, else the server's. ``auto`` is ``transcript``: no
    measurement has yet shown that hearing answers better or sooner (scripts/research/realtime_audio_modes.py)."""
    for choice in (session_choice, server_choice):
        if choice in ("direct", "transcript"):
            return str(choice)
        if choice == "auto":
            break
    return "transcript"


def wav_of(pcm: bytes, rate: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    return out.getvalue()


def client_wav(data: str, input_format: str) -> bytes:
    """A client item's base64 ``audio``, in the session's input format, as WAV."""
    pcm = base64.b64decode(data)
    fmt = input_format.lower()
    if fmt == "g711_ulaw":
        pcm = decode_g711_ulaw(pcm)
    elif fmt == "g711_alaw":
        pcm = decode_g711_alaw(pcm)
    return wav_of(pcm, 8000 if "g711" in fmt else 24000)


def keep_within(items: list, budget: int) -> None:
    """Release the oldest kept audio once it passes ``budget`` bytes, down to half; the newest always stays."""
    kept = [i for i in items if getattr(i, "wav", None)]
    total = sum(len(i.wav) for i in kept)
    if total <= budget:
        return
    for item in kept[:-1]:
        total -= len(item.wav)
        item.wav = None
        if total <= budget // 2:
            return


def part_seconds(part: dict) -> float | None:
    """The length of an ``input_audio`` part's WAV, from its header; None when it is not one."""
    try:
        data = base64.b64decode(part["input_audio"]["data"])
        with wave.open(io.BytesIO(data)) as w:
            seconds: float = w.getnframes() / w.getframerate()
            return seconds
    except (KeyError, TypeError, ValueError, EOFError, wave.Error, ZeroDivisionError):
        return None


def client_audio_bytes(content: object) -> int:
    """Base64 audio a client put into an item's content, as stored."""
    parts = content if isinstance(content, list) else []
    return sum(
        len(p["audio"])
        for p in parts
        if isinstance(p, dict) and isinstance(p.get("audio"), str)
    )


def held_bytes(items: list) -> int:
    """All audio a conversation holds: committed turns' WAV and clients' base64."""
    return sum(
        len(getattr(i, "wav", None) or b"") + client_audio_bytes(i.content)
        for i in items
    )


def audio_part(wav: bytes) -> dict:
    data = base64.b64encode(wav).decode()
    return {"type": "input_audio", "input_audio": {"data": data, "format": "wav"}}
